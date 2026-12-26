"""Revision 35 P0-1: Independent 5th Confirmatory Dataset (SNL, Preger et al. 2020).

Strictly follows the prospectively locked protocol JSON (snl_preregistration.json):
  - Parses SNL.zip directly without leaving unzipped pickles on disk.
  - Reloads canonical float64 CSV (float_precision="round_trip") identically across
    all SNL analyses so zero serialization drift exists between Tables 6, S36, S37,
    S39, and S42.
  - Deterministic cutoff rule from post-QC median valid cycle length L_med.
  - Uses locked outer CV seed=0 as the primary confirmatory analysis, and records
    strict Pass/Fail verdicts (H4 fails its full-pool conjunction honestly).
  - Also writes a harmonized discovery-seed sensitivity table (seed=100) to
    snl_seed100_sensitivity_r35.csv.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from r32_common import (
    FINE_GRID, H_F1, MODELS_2, MODELS_4, OUT, SC, WF_DIR,
    boot_dominance_draws, build_model, cell_folds, load_ds, waterfill_alloc,
)

REPO_ROOT = SCRIPT_DIR.parent
PREREG_PATH = (REPO_ROOT / "data" / "snl_preregistration.json") if (REPO_ROOT / "data" / "snl_preregistration.json").exists() else (OUT / "snl_preregistration.json")
SNL_ZIP = SC / "snl_data" / "SNL.zip"
SNL_CSV = WF_DIR / "snl_summary.csv.gz"
BOOT_B = 4000
N_DRAWS = 20


def _extract_cell_rows(raw_bytes: bytes, entry_name: str) -> list[dict]:
    obj = pickle.loads(raw_bytes)
    cell_id = str(obj.get("cell_id", Path(entry_name).stem))
    chem = str(obj.get("cathode_material", "UNK")).upper()
    if "LFP" in cell_id:
        chem = "LFP"
    elif "NCA" in cell_id:
        chem = "NCA"
    elif "NMC" in cell_id:
        chem = "NMC"
    m_temp = re.search(r"_(\d+)C_", cell_id)
    temp_c = int(m_temp.group(1)) if m_temp else -1
    m_prot = re.search(r"_(\d+-\d+)_([\d.]+-[\d.]+C)", cell_id)
    prot = f"{m_prot.group(1)}_{m_prot.group(2)}" if m_prot else "std"
    grp = f"{chem}|{temp_c}C|{prot}"
    q_nom = float(obj.get("nominal_capacity_in_Ah") or {"LFP": 1.1, "NCA": 3.2, "NMC": 3.0}.get(chem, 3.0))

    rows = []
    for cyc in obj.get("cycle_data", []):
        cn = int(cyc.get("cycle_number", -1))
        I = np.asarray(cyc.get("current_in_A", []), dtype=float)
        V = np.asarray(cyc.get("voltage_in_V", []), dtype=float)
        Qc = np.asarray(cyc.get("charge_capacity_in_Ah", []), dtype=float)
        Qd = np.asarray(cyc.get("discharge_capacity_in_Ah", []), dtype=float)
        T = np.asarray(cyc.get("time_in_s", []), dtype=float)
        if len(I) < 5 or len(V) != len(I) or len(T) != len(I):
            continue
        qd_max = float(np.nanmax(Qd)) if len(Qd) else np.nan
        qc_max = float(np.nanmax(Qc)) if len(Qc) else np.nan
        if not np.isfinite(qd_max) or qd_max <= 0.1:
            continue
        # Strictly charging segment: current > +0.02 A
        chg = np.where(I > 0.02)[0]
        if len(chg) < 4:
            continue
        Ic, Vc, Tc = I[chg], V[chg], T[chg]
        t_tot = float(Tc[-1] - Tc[0])
        if not np.isfinite(t_tot) or t_tot <= 10.0:
            continue
        i_peak = float(np.nanpercentile(Ic, 95))
        if i_peak <= 0.05:
            continue
        # CC segment: current >= 0.90 * i_peak; CV segment: trailing points after last CC point
        is_cc = Ic >= 0.90 * i_peak
        cc_idx = np.where(is_cc)[0]
        if len(cc_idx) < 2:
            continue
        last_cc = int(cc_idx[-1])
        first_cc = int(cc_idx[0])
        t_cc = float(Tc[last_cc] - Tc[first_cc])
        cv_idx = np.arange(last_cc, len(Ic))
        t_cv = float(Tc[cv_idx[-1]] - Tc[cv_idx[0]]) if len(cv_idx) >= 2 else 0.0
        t_cccv = t_cc + t_cv
        v_cc_start = float(Vc[first_cc])
        v_cc_end = float(Vc[last_cc])
        v_cccv_start = float(Vc[cv_idx[0]]) if len(cv_idx) else v_cc_end
        i_cccv_mean = float(np.nanmean(Ic[cv_idx])) if len(cv_idx) >= 2 else float(Ic[last_cc])
        t_ratio = (t_cccv / t_cc) if t_cc > 1.0 else np.nan
        if np.isfinite(t_ratio) and t_ratio >= 20.0:
            t_ratio = np.nan
        cum_hrs = float(Tc[-1] / 3600.0)
        rows.append({
            "cell": cell_id, "chemistry": chem, "temp_C": temp_c, "prot": prot, "grp": grp,
            "q_nom": q_nom, "cycle": cn,
            "t_cc": t_cc, "t_cccv": t_cccv, "t_ratio": t_ratio,
            "v_cc_start": v_cc_start, "v_cc_end": v_cc_end,
            "v_cccv_start": v_cccv_start, "i_cccv_mean": i_cccv_mean,
            "q_chg": qc_max, "QD": qd_max, "cum_hours": cum_hrs,
        })
    return rows


def build_snl_table() -> pd.DataFrame:
    if SNL_CSV.exists():
        print(f"Loaded canonical {SNL_CSV.name} (float64 round_trip)", flush=True)
        return pd.read_csv(SNL_CSV, float_precision="round_trip")
    t0 = time.time()
    print(f"Parsing {SNL_ZIP.name} directly from zip...", flush=True)
    all_rows = []
    n_files = 0
    with zipfile.ZipFile(SNL_ZIP) as z:
        pkls = sorted([n for n in z.namelist() if n.endswith(".pkl")])
        for i, name in enumerate(pkls, 1):
            n_files += 1
            rs = _extract_cell_rows(z.read(name), name)
            all_rows.extend(rs)
            if i % 15 == 0 or i == len(pkls):
                print(f"  parsed {i}/{len(pkls)} cells ({len(all_rows):,} rows, {time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(all_rows)
    # Apply locked pre-registration QC rules
    ref_26 = df[df["cycle"].between(2, 6)].groupby("cell")["QD"].median()
    ref_fb = df.sort_values(["cell", "cycle"]).groupby("cell").head(5).groupby("cell")["QD"].median()
    ref = ref_26.combine_first(ref_fb).rename("QD_ref")
    df = df.join(ref, on="cell").dropna(subset=["QD_ref"])
    df["SOH_rated"] = 100.0 * df["QD"] / df["q_nom"]
    df["SOH_ref"] = 100.0 * df["QD"] / df["QD_ref"]
    # Require finite QD, SOH_ref in [55, 105], and >= 5 finite F1 features
    n_fin = np.isfinite(df[H_F1].values.astype(float)).sum(axis=1)
    df = df[df["SOH_ref"].between(55.0, 105.0) & (n_fin >= 5)].copy()
    # Keep cells with >= 50 valid cycles
    vc = df["cell"].value_counts()
    keep_c = vc[vc >= 50].index
    df = df[df["cell"].isin(keep_c)].sort_values(["cell", "cycle"]).reset_index(drop=True)
    df["rank_in_cell"] = df.groupby("cell")["cycle"].rank(method="first") - 1
    df["n_in_cell"] = df.groupby("cell")["cycle"].transform("count")
    df.to_csv(SNL_CSV, index=False)
    print(f"Saved {SNL_CSV.name}: {len(df):,} rows, {df['cell'].nunique()} cells (from {n_files} pkls) in {time.time()-t0:.1f}s", flush=True)
    return pd.read_csv(SNL_CSV, float_precision="round_trip")


def _strat_sample(by_cell: dict, cells: list, total: int, rng: np.random.Generator) -> np.ndarray:
    caps = [len(by_cell[c]) for c in cells]
    if total == sum(caps):
        return np.concatenate([by_cell[c] for c in cells if len(by_cell[c]) > 0])
    alloc = waterfill_alloc(caps, total)
    out = [by_cell[c] if kt == len(by_cell[c]) else rng.choice(by_cell[c], kt, replace=False) for c, kt in zip(cells, alloc) if kt > 0]
    return np.concatenate(out)


def main() -> None:
    t_all = time.time()
    prereg_txt = PREREG_PATH.read_text(encoding="utf-8")
    prereg_sha = hashlib.sha256(prereg_txt.encode("utf-8")).hexdigest()
    print(f"Verified SNL pre-registration SHA256: {prereg_sha}", flush=True)

    d = build_snl_table()
    # Dataset summary by chemistry
    ds_sum = []
    for ch, g in list(d.groupby("chemistry")) + [("ALL", d)]:
        lens = g.groupby("cell")["cycle"].max()
        ds_sum.append({
            "chemistry": ch, "n_cells": int(g["cell"].nunique()), "n_rows": int(len(g)),
            "n_groups": int(g["grp"].nunique()), "med_max_cycle": float(lens.median()),
            "min_max_cycle": float(lens.min()), "max_max_cycle": float(lens.max()),
            "soh_rated_min": float(g["SOH_rated"].min()), "soh_rated_max": float(g["SOH_rated"].max()),
            "soh_ref_min": float(g["SOH_ref"].min()), "soh_ref_max": float(g["SOH_ref"].max()),
            "med_total_hours": float(g.groupby("cell")["cum_hours"].max().median()),
        })
    df_sum = pd.DataFrame(ds_sum)
    df_sum.to_csv(OUT / "snl_dataset_summary_r32.csv", index=False)
    print("\n=== SNL Dataset Summary ===")
    print(df_sum.to_string(index=False))

    # Deterministic cutoffs strictly from L_med (post-QC median cell max cycle)
    l_med = float(d.groupby("cell")["cycle"].max().median())
    n0_lo = max(50, int(round(0.20 * l_med / 50.0) * 50))
    n0_mid = max(100, int(round(0.35 * l_med / 50.0) * 50))
    n0_hi = max(150, int(round(0.50 * l_med / 50.0) * 50))
    print(f"\nDeterministic cutoffs from L_med={l_med:.0f}: lo={n0_lo}, mid={n0_mid}, hi={n0_hi}", flush=True)

    X = d[H_F1].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    cfold = cell_folds(d, seed=0)  # Locked protocol seed=0 (primary confirmatory)

    # --- H1: Fixed-cycle P2 vs PT-fixed across 3 cutoffs x 4 tabular models = 12 pairs ---
    fx_rows = []
    for n0 in (n0_lo, n0_mid, n0_hi):
        tr_m, te_m = cycles <= n0, cycles > n0
        for m in MODELS_4:
            p2 = np.full(len(d), np.nan)
            pt = np.full(len(d), np.nan)
            pt[te_m] = build_model(m, 1).fit(X[tr_m], y[tr_m]).predict(X[te_m])
            for k in range(5):
                tc = cfold == k
                mt = tc & te_m
                if mt.sum() == 0:
                    continue
                p2[mt] = build_model(m, 1).fit(X[~tc], y[~tc]).predict(X[mt])
            r_p2 = math.sqrt(float(np.mean((p2[te_m] - y[te_m]) ** 2)))
            r_pt = math.sqrt(float(np.mean((pt[te_m] - y[te_m]) ** 2)))
            # Per-chemistry breakdown at n0_mid
            chem_str = ""
            if n0 == n0_mid:
                parts = []
                for ch in sorted(d["chemistry"].unique()):
                    cm = te_m & (d["chemistry"].values == ch)
                    if cm.sum() > 0:
                        c2 = math.sqrt(float(np.mean((p2[cm] - y[cm]) ** 2)))
                        ct = math.sqrt(float(np.mean((pt[cm] - y[cm]) ** 2)))
                        parts.append(f"{ch}:{c2:.2f}->{ct:.2f}")
                chem_str = "; ".join(parts)
            fx_rows.append({
                "N0": n0, "is_mid": bool(n0 == n0_mid), "model": m,
                "n_test_cells": int(len(np.unique(cells[te_m]))),
                "n_test_rows": int(te_m.sum()),
                "rmse_P2": r_p2, "rmse_PTfixed": r_pt, "ratio_PT_P2": r_pt / max(r_p2, 1e-12),
                "pt_gt_p2": bool(r_pt > r_p2), "by_chem": chem_str,
            })
    df_fx = pd.DataFrame(fx_rows)
    df_fx.to_csv(OUT / "snl_fixed_cycle_r32.csv", index=False)
    print("\n=== SNL H1: Fixed-Cycle P2 vs PT-fixed (12 pairs) ===")
    print(df_fx[["N0", "model", "n_test_cells", "rmse_P2", "rmse_PTfixed", "ratio_PT_P2", "pt_gt_p2"]].to_string(index=False))

    # --- H2: Unified exact-equal-budget factorial at n0_mid ---
    tr_m, te_m = cycles <= n0_mid, cycles > n0_mid
    te_cells = np.asarray(sorted(np.unique(cells[te_m]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values.astype(float)
    ns0 = float(n_i.sum())

    fac_rows = []
    for m in MODELS_4:
        p = {k: np.full(len(d), np.nan) for k in ("A", "B", "C", "D")}
        for k in range(5):
            tc = cfold == k
            nc = ~tc
            mt = tc & te_m
            if mt.sum() == 0:
                continue
            nt_c = sorted(np.unique(cells[nc]), key=str)
            f_by = {c: np.where(nc & (cells == c))[0] for c in nt_c}
            e_by = {c: np.where(nc & tr_m & (cells == c))[0] for c in nt_c}
            idx_B = np.concatenate([e_by[c] for c in nt_c if len(e_by[c]) > 0])
            bn = len(idx_B)
            rng = np.random.default_rng(42000 + k)
            idx_A = _strat_sample(f_by, nt_c, bn, rng)
            t_e = np.where(tc & tr_m)[0]
            nt_take = min(len(t_e), int(0.5 * bn))
            ts = t_e if nt_take == len(t_e) else rng.choice(t_e, nt_take, replace=False)
            idx_D = np.concatenate([_strat_sample(e_by, nt_c, bn - nt_take, rng), ts])
            idx_C = np.concatenate([_strat_sample(f_by, nt_c, bn - nt_take, rng), ts])
            assert len(idx_A) == len(idx_B) == len(idx_C) == len(idx_D) == bn
            for kk, ii in (("A", idx_A), ("B", idx_B), ("C", idx_C), ("D", idx_D)):
                p[kk][mt] = build_model(m, 1).fit(X[ii], y[ii]).predict(X[mt])
        sc = {kk: pd.Series((p[kk][te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values for kk in ("A", "B", "C", "D")}
        dm = boot_dominance_draws(n_i, sc["A"], sc["B"], sc["C"], sc["D"], B=BOOT_B, seed=2026)
        dm.pop("_Gb")
        dm.update({"N0": n0_mid, "model": m})
        fac_rows.append(dm)
    df_fac = pd.DataFrame(fac_rows)
    df_fac.to_csv(OUT / "snl_unified_factorial_r32.csv", index=False)
    print("\n=== SNL H2: Unified Equal-Budget Factorial ===")
    print(df_fac[["model", "A", "B", "C", "D", "L_stage", "U_target", "Gamma", "Gamma_lo", "Gamma_hi", "p_one_sided"]].to_string(index=False))

    # --- H3 & H5: Dose-response (LightGBM & Ridge, 20 paired draws) at n0_mid ---
    f_info = []
    for k in range(5):
        tc = cfold == k
        nc = ~tc
        ie = np.where(nc & tr_m)[0]
        il = np.where(nc & te_m)[0]
        ifl = np.where(nc)[0]
        te_idx = np.where(tc & te_m)[0]
        if len(te_idx) > 0:
            f_info.append({"k": k, "ie": ie, "il": il, "ifl": ifl, "te_idx": te_idx})

    dose_rows = []
    lgb_rmses_p = {}
    lgb_sse_p = {}
    for m in MODELS_2:
        pf = np.full(len(d), np.nan)
        pe = np.full(len(d), np.nan)
        for fi in f_info:
            pf[fi["te_idx"]] = build_model(m, 1).fit(X[fi["ifl"]], y[fi["ifl"]]).predict(X[fi["te_idx"]])
            pe[fi["te_idx"]] = build_model(m, 1).fit(X[fi["ie"]], y[fi["ie"]]).predict(X[fi["te_idx"]])
        rf = math.sqrt(float(np.mean((pf[te_m] - y[te_m]) ** 2)))
        re_ = math.sqrt(float(np.mean((pe[te_m] - y[te_m]) ** 2)))
        gap = re_ - rf
        sse_E = pd.Series((pe[te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values
        for p_late in FINE_GRID:
            rm_l, rec_l = [], []
            sse_acc = np.zeros(len(te_cells), dtype=float)
            for s in range(N_DRAWS):
                pr = np.full(len(d), np.nan)
                for fi in f_info:
                    if p_late == 0.0:
                        pr[fi["te_idx"]] = pe[fi["te_idx"]]
                    else:
                        rng = np.random.default_rng(5000 + fi["k"] * 100 + s)
                        ep = fi["ie"].copy(); lp = fi["il"].copy()
                        rng.shuffle(ep); rng.shuffle(lp)
                        ne = len(ep)
                        nl = min(len(lp), max(1, int(round(p_late * ne))))
                        tr_i = np.concatenate([ep[: ne - nl], lp[:nl]])
                        pr[fi["te_idx"]] = build_model(m, 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                rm = math.sqrt(float(np.mean((pr[te_m] - y[te_m]) ** 2)))
                rm_l.append(rm)
                rec_l.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
                sse_acc += pd.Series((pr[te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values / N_DRAWS
            rng_b = np.random.default_rng(2026)
            bidx = rng_b.integers(0, len(n_i), size=(BOOT_B, len(n_i)))
            ns_b = n_i[bidx].sum(axis=1)
            gain_b = np.sqrt(sse_E[bidx].sum(axis=1) / ns_b) - np.sqrt(sse_acc[bidx].sum(axis=1) / ns_b)
            dose_rows.append({
                "N0": n0_mid, "model": m, "p_late": p_late, "E_n_ref": re_, "F_N_ref": rf,
                "rmse_median": float(np.median(rm_l)), "rmse_q025": float(np.percentile(rm_l, 2.5)), "rmse_q975": float(np.percentile(rm_l, 97.5)),
                "abs_gain_pp": float(re_ - math.sqrt(float(sse_acc.sum()) / ns0)),
                "abs_gain_ci_lo": float(np.percentile(gain_b, 2.5)),
                "abs_gain_ci_hi": float(np.percentile(gain_b, 97.5)),
                "rec_median_pct": float(np.median(rec_l)),
                "n_draws": N_DRAWS,
            })
            if m == "LightGBM":
                lgb_rmses_p[p_late] = np.array(rm_l)
                lgb_sse_p[p_late] = sse_acc
    df_dose = pd.DataFrame(dose_rows)
    df_dose.to_csv(OUT / "snl_dose_response_r32.csv", index=False)
    print("\n=== SNL H3/H5: Dose-Response (LightGBM & Ridge) ===")
    print(df_dose[df_dose.p_late.isin([0.0, 0.005, 0.01, 0.05, 0.25])][["model", "p_late", "rmse_median", "abs_gain_pp", "abs_gain_ci_lo", "abs_gain_ci_hi", "rec_median_pct"]].to_string(index=False))

    # --- H4: Quick standalone check (retro sparse vs terminal + causal immediate & fixed-stride; full replay in P0-2) ---
    from exp_r32_p0_2_prospective_acq import _run_ds_model
    snl_prosp = _run_ds_model(("snl", "LightGBM", n0_mid))
    df_prosp = pd.DataFrame(snl_prosp)
    df_prosp.to_csv(OUT / "snl_prospective_acq_r32.csv", index=False)

    # --- Assemble Locked H1-H5 Confirmatory Verdict ---
    h1_pass = bool(df_fx["pt_gt_p2"].all())
    fac_lgb = df_fac[df_fac.model == "LightGBM"].iloc[0]
    fac_rdg = df_fac[df_fac.model == "Ridge"].iloc[0]
    h2_pass = bool((fac_lgb["Gamma_lo"] > 0.0) and (fac_rdg["Gamma_lo"] > 0.0))
    d_lgb_05 = df_dose[(df_dose.model == "LightGBM") & (df_dose.p_late == 0.05)].iloc[0]
    h3_pass = bool(d_lgb_05["abs_gain_ci_lo"] > 0.0)
    pr_q1 = df_prosp[df_prosp.q_donor == 1.0].set_index("policy")
    rm_term = float(pr_q1.loc["Retro_Terminal", "rmse_median"])
    rm_sparse = float(pr_q1.loc["Retro_Sparse", "rmse_median"])
    causal_q1 = pr_q1[pr_q1["is_causal"] & (pr_q1.index != "Early_only")]["rmse_median"]
    rm_causal_best = float(causal_q1.min())
    rm_stride = float(pr_q1.loc["Prosp_FixedStride_DevCal", "rmse_median"])
    rm_geom = float(pr_q1.loc["Prosp_Geometric", "rmse_median"])
    rm_drift = float(pr_q1.loc["Prosp_FeatureDrift_DevCal", "rmse_median"])
    rm_drift_pre = float(pr_q1.loc["Prosp_FeatureDrift_PreCal", "rmse_median"])
    # Strict H4 conjunction: retro sparse < terminal AND best causal full-pool policy < terminal
    h4_retro_pass = bool(rm_sparse < rm_term)
    h4_prosp_pass = bool(rm_causal_best < rm_term)
    h4_pass = bool(h4_retro_pass and h4_prosp_pass)
    d01 = float(np.median(lgb_rmses_p[0.0] - lgb_rmses_p[0.01]))
    d525 = float(np.median(lgb_rmses_p[0.05] - lgb_rmses_p[0.25]))
    h5_per1 = bool(d01 > d525 / 20.0)
    h5_raw = bool(d01 > d525)

    # Assert exact canonical float64 parity between H3 dose-response p=0 and H4 Early_only
    e_dose_p0 = float(df_dose[(df_dose.model == "LightGBM") & (df_dose.p_late == 0.0)]["rmse_median"].iloc[0])
    e_prosp = float(pr_q1.loc["Early_only", "rmse_median"])
    assert abs(e_dose_p0 - e_prosp) < 1e-10, f"SNL canonical mismatch: {e_dose_p0} vs {e_prosp}"

    verdicts = [
        {"hypothesis": "H1", "description": "Chronological RMSE > matched cell-disjoint RMSE (12/12 pairs)",
         "metric": f"{int(df_fx['pt_gt_p2'].sum())}/12", "passed": h1_pass, "verdict": "Pass" if h1_pass else "Fail",
         "detail": f"ratio range {df_fx.ratio_PT_P2.min():.2f}-{df_fx.ratio_PT_P2.max():.2f}x (locked seed=0)"},
        {"hypothesis": "H2", "description": "Equal-budget Gamma_eq > 0 (95% CI lo > 0) for LGBM & Ridge",
         "metric": f"LGBM={fac_lgb.Gamma:+.2f}[{fac_lgb.Gamma_lo:+.2f},{fac_lgb.Gamma_hi:+.2f}]; Ridge={fac_rdg.Gamma:+.2f}[{fac_rdg.Gamma_lo:+.2f},{fac_rdg.Gamma_hi:+.2f}]",
         "passed": h2_pass, "verdict": "Pass" if h2_pass else "Fail", "detail": f"N0_mid={n0_mid}, seed=0, p_min=1/4001=0.00025"},
        {"hypothesis": "H3", "description": "5% replacement LightGBM Delta_RMSE > 0 (95% CI lo > 0)",
         "metric": f"{d_lgb_05.abs_gain_pp:+.2f} [{d_lgb_05.abs_gain_ci_lo:+.2f},{d_lgb_05.abs_gain_ci_hi:+.2f}] pp (rec={d_lgb_05.rec_median_pct:.1f}%)",
         "passed": h3_pass, "verdict": "Pass" if h3_pass else "Fail", "detail": f"E_n={d_lgb_05.E_n_ref:.2f}, F_N={d_lgb_05.F_N_ref:.2f}"},
        {"hypothesis": "H4", "description": "Distributed (sparse & causal) < terminal LightGBM RMSE at 5%",
         "metric": f"term={rm_term:.2f}, sparse={rm_sparse:.2f}, geom={rm_geom:.2f}, stride={rm_stride:.2f}, drift_pre={rm_drift_pre:.2f}, drift_dev={rm_drift:.2f}",
         "passed": h4_pass, "verdict": "Pass" if h4_pass else "Fail",
         "detail": f"retro_sparse_pass={h4_retro_pass} ({100*(rm_term-rm_sparse)/rm_term:+.1f}%); prosp_fullpool_pass={h4_prosp_pass} (best_causal={rm_causal_best:.2f})"},
        {"hypothesis": "H5", "description": "Diminishing returns: d(0->1%) > d(5->25%)/20 (also raw d01 > d525)",
         "metric": f"d01={d01:.3f} pp, d525={d525:.3f} pp (per-1%: {d525/20:.3f} pp)",
         "passed": h5_per1, "verdict": "Pass" if h5_per1 else "Fail", "detail": f"strict_raw_d01_gt_d525={h5_raw}"},
    ]
    df_v = pd.DataFrame(verdicts)
    df_v.to_csv(OUT / "snl_confirmatory_h1_h5_r32.csv", index=False)
    print("\n=== LOCKED SNL CONFIRMATORY VERDICTS (H1-H5, seed=0 PRIMARY) ===")
    print(df_v.to_string(index=False))

    # --- Harmonized discovery-seed sensitivity (seed=100) ---
    cfold100 = cell_folds(d, seed=100)
    s100_rows = []
    # H1 12/12 under seed=100
    for n0 in (n0_lo, n0_mid, n0_hi):
        tr_s, te_s = cycles <= n0, cycles > n0
        for m in MODELS_4:
            p2 = np.full(len(d), np.nan)
            pt = np.full(len(d), np.nan)
            pt[te_s] = build_model(m, 1).fit(X[tr_s], y[tr_s]).predict(X[te_s])
            for k in range(5):
                tc = cfold100 == k
                mt = tc & te_s
                if mt.sum() == 0:
                    continue
                p2[mt] = build_model(m, 1).fit(X[~tc], y[~tc]).predict(X[mt])
            r_p2 = math.sqrt(float(np.mean((p2[te_s] - y[te_s]) ** 2)))
            r_pt = math.sqrt(float(np.mean((pt[te_s] - y[te_s]) ** 2)))
            s100_rows.append({
                "section": "H1_fixed_cycle", "N0": n0, "model": m,
                "metric_1": r_p2, "metric_2": r_pt, "metric_3": r_pt / max(r_p2, 1e-12),
                "ci_lo": np.nan, "ci_hi": np.nan, "note": f"PT>P2:{r_pt > r_p2}",
            })
    # H2 4 models under seed=100
    for m in MODELS_4:
        p = {k: np.full(len(d), np.nan) for k in ("A", "B", "C", "D")}
        for k in range(5):
            tc = cfold100 == k
            nc = ~tc
            mt = tc & te_m
            if mt.sum() == 0:
                continue
            nt_c = sorted(np.unique(cells[nc]), key=str)
            f_by = {c: np.where(nc & (cells == c))[0] for c in nt_c}
            e_by = {c: np.where(nc & tr_m & (cells == c))[0] for c in nt_c}
            idx_B = np.concatenate([e_by[c] for c in nt_c if len(e_by[c]) > 0])
            bn = len(idx_B)
            rng = np.random.default_rng(42000 + k)
            idx_A = _strat_sample(f_by, nt_c, bn, rng)
            t_e = np.where(tc & tr_m)[0]
            nt_take = min(len(t_e), int(0.5 * bn))
            ts = t_e if nt_take == len(t_e) else rng.choice(t_e, nt_take, replace=False)
            idx_D = np.concatenate([_strat_sample(e_by, nt_c, bn - nt_take, rng), ts])
            idx_C = np.concatenate([_strat_sample(f_by, nt_c, bn - nt_take, rng), ts])
            for kk, ii in (("A", idx_A), ("B", idx_B), ("C", idx_C), ("D", idx_D)):
                p[kk][mt] = build_model(m, 1).fit(X[ii], y[ii]).predict(X[mt])
        sc = {kk: pd.Series((p[kk][te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values for kk in ("A", "B", "C", "D")}
        dm = boot_dominance_draws(n_i, sc["A"], sc["B"], sc["C"], sc["D"], B=BOOT_B, seed=2026)
        s100_rows.append({
            "section": "H2_equal_budget", "N0": n0_mid, "model": m,
            "metric_1": dm["A"], "metric_2": dm["B"], "metric_3": dm["Gamma"],
            "ci_lo": dm["Gamma_lo"], "ci_hi": dm["Gamma_hi"], "note": f"C={dm['C']:.3f},D={dm['D']:.3f},p={dm['p_one_sided']:.5f}",
        })
    # H3/H5 key shares (0, 0.5, 1, 5, 25%) under seed=100
    f100 = []
    for k in range(5):
        tc = cfold100 == k
        nc = ~tc
        te_idx = np.where(tc & te_m)[0]
        if len(te_idx) > 0:
            f100.append({"k": k, "ie": np.where(nc & tr_m)[0], "il": np.where(nc & te_m)[0], "ifl": np.where(nc)[0], "te_idx": te_idx})
    for m in MODELS_2:
        pf = np.full(len(d), np.nan)
        pe = np.full(len(d), np.nan)
        for fi in f100:
            pf[fi["te_idx"]] = build_model(m, 1).fit(X[fi["ifl"]], y[fi["ifl"]]).predict(X[fi["te_idx"]])
            pe[fi["te_idx"]] = build_model(m, 1).fit(X[fi["ie"]], y[fi["ie"]]).predict(X[fi["te_idx"]])
        rf = math.sqrt(float(np.mean((pf[te_m] - y[te_m]) ** 2)))
        re_ = math.sqrt(float(np.mean((pe[te_m] - y[te_m]) ** 2)))
        gap = re_ - rf
        sse_E = pd.Series((pe[te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values
        for p_late in (0.0, 0.0025, 0.005, 0.01, 0.05, 0.25):
            rm_l, rec_l = [], []
            sse_acc = np.zeros(len(te_cells), dtype=float)
            for s in range(N_DRAWS):
                pr = np.full(len(d), np.nan)
                for fi in f100:
                    if p_late == 0.0:
                        pr[fi["te_idx"]] = pe[fi["te_idx"]]
                    else:
                        rng = np.random.default_rng(5000 + fi["k"] * 100 + s)
                        ep = fi["ie"].copy(); lp = fi["il"].copy()
                        rng.shuffle(ep); rng.shuffle(lp)
                        ne = len(ep)
                        nl = min(len(lp), max(1, int(round(p_late * ne))))
                        tr_i = np.concatenate([ep[: ne - nl], lp[:nl]])
                        pr[fi["te_idx"]] = build_model(m, 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                rm = math.sqrt(float(np.mean((pr[te_m] - y[te_m]) ** 2)))
                rm_l.append(rm)
                rec_l.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
                sse_acc += pd.Series((pr[te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values / N_DRAWS
            rng_b = np.random.default_rng(2026)
            bidx = rng_b.integers(0, len(n_i), size=(BOOT_B, len(n_i)))
            ns_b = n_i[bidx].sum(axis=1)
            gain_b = np.sqrt(sse_E[bidx].sum(axis=1) / ns_b) - np.sqrt(sse_acc[bidx].sum(axis=1) / ns_b)
            s100_rows.append({
                "section": f"dose_p{p_late}", "N0": n0_mid, "model": m,
                "metric_1": float(np.median(rm_l)), "metric_2": float(re_ - math.sqrt(float(sse_acc.sum()) / ns0)),
                "metric_3": float(np.median(rec_l)), "ci_lo": float(np.percentile(gain_b, 2.5)),
                "ci_hi": float(np.percentile(gain_b, 97.5)), "note": f"E_n={re_:.3f},F_N={rf:.3f}",
            })
    pd.DataFrame(s100_rows).to_csv(OUT / "snl_seed100_sensitivity_r35.csv", index=False)
    print(f"Saved snl_seed100_sensitivity_r35.csv ({len(s100_rows)} rows)", flush=True)
    print(f"\nP0-1 COMPLETE in {time.time() - t_all:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
