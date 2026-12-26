"""Round-2 Experiment 3: Empirical Batch-Level Inference & Distance Reference Audit
1. empirical_batch_level_inference.csv
   Cell/policy-level vs group/batch-level inference sensitivity for LightGBM - Ridge on:
   MATR P2 (135c vs 3b), MATR P3-3b (135c vs 3b), MATR P3-pol70 all-rows & late-40% (70p vs 3b),
   XJTU P2 (55c vs 6b), XJTU P3-6b (55c vs 6b), TJU P3-11g (130c vs 11g).
   Reports U_unit, G_eff, p_unit, G_group, p_min_group=2^{1-G}, exact p_group_se & p_group_rmse,
   sign concordance, per-group deltas, leave-one-group-out min/max delta, and scope tag.

2. matr_3regime_ranking_summary.csv
   Exact canonical 3-row MATR 70-policy LOGO summary:
   All cycles F1 | Late 40% F1 | All cycles F1+

3. distance_reference_audit.csv
   Training-only NN distance references: LORO vs LOCO vs LOGO across all 4 datasets
   (P0, P2, P3_canonical, PT; LightGBM): far_share_pct, Spearman(dist, |e|),
   AUROC(top 20% |e|), AUROC(|e|>2pp), risk-coverage RMSE at {50%, 75%, 100%}.
"""
from __future__ import annotations
import os

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
MR = SC / "new_results" / "major_rev"
OUT = SC / "new_results" / "major_rev_r2"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, folds, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import build_f1p

DATASETS = ("matr", "hust", "xjtu", "tju")


def signflip_test(diffs: np.ndarray, n_mc: int = 200000, seed: int = 42) -> tuple[float, str, float]:
    d = np.asarray(diffs, dtype=float)
    d = d[np.abs(d) > 1e-15]
    u = len(d)
    if u == 0:
        return 1.0, "degenerate", 1.0
    p_min = float(2.0 ** (1 - u))
    obs = abs(float(np.sum(d)))
    tol = max(1e-12, 1e-11 * obs)
    if u <= 16:
        n_tot = 1 << u
        bits = (np.arange(n_tot, dtype=np.uint32)[:, None] >> np.arange(u, dtype=np.uint32)) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        sums = np.abs(signs @ d)
        cnt = int(np.sum(sums >= obs - tol))
        if obs > 0:
            assert cnt >= 2, f"Exact sign-flip count < 2: cnt={cnt}, obs={obs}"
        if np.any(d > 0) and np.any(d < 0):
            assert cnt >= 4, f"Mixed-sign exact sign-flip count < 4: cnt={cnt}, obs={obs}"
        return float(cnt / n_tot), "exact_enum", p_min
    rng = np.random.default_rng(seed)
    ge = 0
    chunk = 50000
    for start in range(0, n_mc, chunk):
        m = min(chunk, n_mc - start)
        s = rng.choice((-1.0, 1.0), size=(m, u))
        ge += int(np.sum(np.abs(s @ d) >= obs - tol))
    return float((ge + 1) / (n_mc + 1)), "monte_carlo_200k", p_min


def kish_geff(diffs: np.ndarray) -> float:
    d = np.abs(np.asarray(diffs, dtype=float))
    denom = float(np.sum(d ** 2))
    return float((np.sum(d) ** 2) / denom) if denom > 0 else 0.0


def run_batch_level_inference():
    t0 = time.time()
    print("=== 3A. EMPIRICAL CELL/POLICY vs GROUP/BATCH-LEVEL INFERENCE ===", flush=True)
    Z = np.load(MR / "canonical_late40_preds.npz", allow_pickle=True)
    rows = []

    def analyze_pair(tag, ds, prot, y, pl, pr, unit_arr, grp_arr, unit_label, scope_tag):
        se_l = (pl - y) ** 2
        se_r = (pr - y) ** 2
        df = pd.DataFrame({"u": unit_arr, "g": grp_arr, "se_l": se_l, "se_r": se_r, "d_se": se_l - se_r})
        rm_l = float(np.sqrt(se_l.mean()))
        rm_r = float(np.sqrt(se_r.mean()))
        u_sum = df.groupby("u")["d_se"].sum().values
        p_u, m_u, _ = signflip_test(u_sum, 200000, 42)
        geff_u = kish_geff(u_sum)

        # Group-level aggregation
        g_agg = df.groupby("g")[["se_l", "se_r", "d_se"]].sum()
        g_mean = df.groupby("g")[["se_l", "se_r"]].mean().pow(0.5)
        g_dse = g_agg["d_se"].values
        g_drm = (g_mean["se_l"] - g_mean["se_r"]).values
        G = len(g_dse)
        p_g_se, m_g, p_min_g = signflip_test(g_dse)
        p_g_rm, _, _ = signflip_test(g_drm)
        wins_g = int(np.sum(g_drm < 0))
        # Leave-one-group-out pooled delta range
        lobo = []
        g_vals = list(g_agg.index)
        for gv in g_vals:
            sub = df[df["g"] != gv]
            lobo.append(float(np.sqrt(sub["se_l"].mean()) - np.sqrt(sub["se_r"].mean())))
        # Per-group summary string
        g_str = "; ".join(f"{gv}:{float(np.sqrt(g_agg.loc[gv,'se_l']/ (df['g']==gv).sum()) - np.sqrt(g_agg.loc[gv,'se_r']/(df['g']==gv).sum())):+.2f}" for gv in g_vals[:6])
        if len(g_vals) > 6:
            g_str += f" (+{len(g_vals)-6} more)"

        rows.append({
            "comparison": tag, "dataset": ds, "protocol": prot, "unit_type": unit_label,
            "lgbm_rmse": round(rm_l, 4), "ridge_rmse": round(rm_r, 4),
            "delta_L_minus_R": round(rm_l - rm_r, 4),
            "U_unit": len(u_sum), "G_eff_unit": round(geff_u, 2),
            "p_unit_se": p_u, "unit_method": m_u,
            "G_group": G, "p_min_group": p_min_g,
            "p_group_se_exact": p_g_se, "p_group_rmse_exact": p_g_rm,
            "groups_favor_lgbm": f"{wins_g}/{G}",
            "logo_delta_min": round(float(min(lobo)), 4),
            "logo_delta_max": round(float(max(lobo)), 4),
            "per_group_deltas": g_str,
            "scope_tag": scope_tag,
        })
        print(
            f"  {tag:24s}: d={rm_l-rm_r:+.3f} | unit(U={len(u_sum):3d},Geff={geff_u:4.1f},p={p_u:.2e}) | "
            f"grp(G={G:2d},pmin={p_min_g:.4f},p_se={p_g_se:.3f},wins={wins_g}/{G}) lobo=[{min(lobo):+.2f},{max(lobo):+.2f}]",
            flush=True,
        )

    # Late-40% comparisons from canonical NPZ
    analyze_pair("MATR_P2_late40", "matr", "P2", Z["matr__y_late"], Z["matr__P2__LightGBM"], Z["matr__P2__Ridge"],
                 Z["matr__cell_late"], Z["matr__grp_late"], "cell", "conditional_cell_generalization")
    analyze_pair("MATR_P3_3b_late40", "matr", "P3_canonical_3b", Z["matr__y_late"], Z["matr__P3_canonical__LightGBM"], Z["matr__P3_canonical__Ridge"],
                 Z["matr__cell_late"], Z["matr__grp_late"], "cell", "descriptive_batch_transfer_G3")
    analyze_pair("MATR_Pol70_LOGO_late40", "matr", "P3_policy70_logo", Z["matr__y_late"], Z["matr__P3_policy70_logo__LightGBM"], Z["matr__P3_policy70_logo__Ridge"],
                 Z["matr__policy_late"], Z["matr__grp_late"], "policy", "policy_conditional_on_3_batches")
    analyze_pair("XJTU_P2_late40", "xjtu", "P2", Z["xjtu__y_late"], Z["xjtu__P2__LightGBM"], Z["xjtu__P2__Ridge"],
                 Z["xjtu__cell_late"], Z["xjtu__grp_late"], "cell", "batch_sensitive_cell_comparison")
    analyze_pair("XJTU_P3_6b_late40", "xjtu", "P3_canonical_6b", Z["xjtu__y_late"], Z["xjtu__P3_canonical__LightGBM"], Z["xjtu__P3_canonical__Ridge"],
                 Z["xjtu__cell_late"], Z["xjtu__grp_late"], "cell", "group_level_inference_G6")
    analyze_pair("TJU_P3_11g_late40", "tju", "P3_canonical_11g", Z["tju__y_late"], Z["tju__P3_canonical__LightGBM"], Z["tju__P3_canonical__Ridge"],
                 Z["tju__cell_late"], Z["tju__grp_late"], "cell", "group_level_inference_G11")

    # Recompute exact MATR 70-policy LOGO on ALL ROWS (F1 and F1+) for 3-regime summary + batch test
    dm_raw, mf1 = load_ds("matr")
    dm, mf1p = build_f1p(dm_raw, mf1)
    ym = dm["SOH_rated"].values.astype(float)
    pol = dm["policy"].values
    bat = dm["batch"].values
    upol = sorted(dm["policy"].unique())
    X1 = dm[mf1].values.astype(float)
    X1p = dm[mf1p].values.astype(float)
    late_m = late_mask(dm)

    summary_3 = []
    for label, Xm, mask_eval in (
        ("All cycles, F1", X1, np.ones(len(dm), dtype=bool)),
        ("Late 40%, F1", X1, late_m),
        ("All cycles, F1+", X1p, np.ones(len(dm), dtype=bool)),
    ):
        pr_r = np.zeros(len(dm))
        pr_l = np.zeros(len(dm))
        for g in upol:
            te = pol == g
            tr = ~te
            pr_r[te] = build_n1("Ridge", DEFAULTS["Ridge"]).fit(Xm[tr], ym[tr]).predict(Xm[te])
            pr_l[te] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(Xm[tr], ym[tr]).predict(Xm[te])
        ye = ym[mask_eval]; plr = pr_r[mask_eval]; pll = pr_l[mask_eval]
        pe = pol[mask_eval]; be = bat[mask_eval]
        dfp = pd.DataFrame({"p": pe, "se_l": (pll - ye) ** 2, "se_r": (plr - ye) ** 2})
        pm = dfp.groupby("p")[["se_l", "se_r"]].mean().pow(0.5)
        pool_l = float(np.sqrt(dfp["se_l"].mean()))
        pool_r = float(np.sqrt(dfp["se_r"].mean()))
        mac_l = float(pm["se_l"].mean())
        mac_r = float(pm["se_r"].mean())
        wins = int((pm["se_l"] < pm["se_r"]).sum())
        p_binom = float(stats.binomtest(wins, len(pm), 0.5).pvalue)
        top5_l = float(100.0 * dfp.groupby("p")["se_l"].sum().sort_values(ascending=False).head(5).sum() / dfp["se_l"].sum())
        top5_r = float(100.0 * dfp.groupby("p")["se_r"].sum().sort_values(ascending=False).head(5).sum() / dfp["se_r"].sum())
        summary_3.append({
            "evaluation_domain": label,
            "pooled_lgbm": round(pool_l, 3), "pooled_ridge": round(pool_r, 3),
            "pooled_winner": "LightGBM" if pool_l < pool_r else "Ridge",
            "macro_lgbm": round(mac_l, 3), "macro_ridge": round(mac_r, 3),
            "macro_winner": "LightGBM" if mac_l < mac_r else "Ridge",
            "lgbm_policy_wins": f"{wins}/70",
            "indep_binomial_p": p_binom,
            "top5_se_lgbm_pct": round(top5_l, 1),
            "top5_se_ridge_pct": round(top5_r, 1),
        })
        if label == "All cycles, F1":
            analyze_pair("MATR_Pol70_LOGO_all", "matr", "P3_policy70_logo_all", ye, pll, plr, pe, be, "policy", "policy_conditional_on_3_batches")

    pd.DataFrame(rows).to_csv(OUT / "empirical_batch_level_inference.csv", index=False)
    pd.DataFrame(summary_3).to_csv(OUT / "matr_3regime_ranking_summary.csv", index=False)
    print("\n  MATR 3-regime summary:\n", pd.DataFrame(summary_3).to_string(index=False), flush=True)
    print(f"Step 3A done in {time.time()-t0:.1f}s\n", flush=True)


def _compute_ref_dists(Xr: np.ndarray, cr: np.ndarray, gr: np.ndarray, ref_type: str, cap: int = 5000, seed: int = 0) -> np.ndarray:
    """Training-only reference NN distances: LORO, LOCO (leave-one-cell-out), LOGO (leave-one-group-out)."""
    n = len(Xr)
    rng = np.random.default_rng(seed)
    idx_sub = np.arange(n) if n <= cap else np.sort(rng.choice(n, size=cap, replace=False))
    Xs = Xr[idx_sub]
    cs = cr[idx_sub]
    gs = gr[idx_sub]
    if ref_type == "LORO":
        nn = NearestNeighbors(n_neighbors=2).fit(Xs)
        return nn.kneighbors(Xs)[0][:, 1]
    if ref_type == "LOCO":
        out = []
        for c in np.unique(cs):
            m = cs == c
            if (~m).sum() == 0:
                continue
            nn = NearestNeighbors(n_neighbors=1).fit(Xs[~m])
            out.append(nn.kneighbors(Xs[m])[0][:, 0])
        return np.concatenate(out) if out else np.array([])
    if ref_type == "LOGO":
        ug = np.unique(gs)
        if len(ug) < 2:
            return np.array([])
        out = []
        for g in ug:
            m = gs == g
            if (~m).sum() == 0:
                continue
            nn = NearestNeighbors(n_neighbors=1).fit(Xs[~m])
            out.append(nn.kneighbors(Xs[m])[0][:, 0])
        return np.concatenate(out) if out else np.array([])
    raise ValueError(ref_type)


def run_distance_reference_audit():
    t0 = time.time()
    print("=== 3B. DISTANCE REFERENCE AUDIT: LORO vs LOCO vs LOGO (LightGBM) ===", flush=True)
    rows = []
    for ds in DATASETS:
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        grps = d["grp"].values
        late = late_mask(d)

        for prot in ("P0", "P2", "P3_canonical", "PT"):
            sp = [(np.where(~late)[0], np.where(late)[0])] if prot == "PT" else list(folds(d, "P3" if prot == "P3_canonical" else prot, 0))
            d_te_all = np.full(len(d), np.nan)
            p_all = np.full(len(d), np.nan)
            far_flags = {rt: np.full(len(d), False) for rt in ("LORO", "LOCO", "LOGO")}
            ref_thr = {rt: [] for rt in ("LORO", "LOCO", "LOGO")}

            for k, (tr, te) in enumerate(sp):
                te_eval = te[late[te]]
                if len(te_eval) == 0:
                    continue
                mdl = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr], y[tr])
                p_all[te_eval] = mdl.predict(X[te_eval])

                imp = SimpleImputer(strategy="median").fit(X[tr])
                sc = StandardScaler().fit(imp.transform(X[tr]))
                Xr = sc.transform(imp.transform(X[tr]))
                Xq = sc.transform(imp.transform(X[te_eval]))
                step = max(1, len(Xr) // 6000)
                nn_q = NearestNeighbors(n_neighbors=1).fit(Xr[::step])
                dq = nn_q.kneighbors(Xq)[0][:, 0]
                d_te_all[te_eval] = dq

                for rt in ("LORO", "LOCO", "LOGO"):
                    d_ref = _compute_ref_dists(Xr, cells[tr], grps[tr], rt, cap=4000, seed=100 + k)
                    if len(d_ref) > 0:
                        thr = float(np.quantile(d_ref, 2.0 / 3.0))
                        ref_thr[rt].append(thr)
                        far_flags[rt][te_eval] = dq > thr

            err = np.abs(p_all[late] - y[late])
            dist = d_te_all[late]
            rho, _ = stats.spearmanr(dist, err)
            y_top20 = (err >= np.quantile(err, 0.80)).astype(int)
            auc_top20 = float(roc_auc_score(y_top20, dist)) if len(np.unique(y_top20)) == 2 else np.nan
            y_gt2 = (err > 2.0).astype(int)
            auc_gt2 = float(roc_auc_score(y_gt2, dist)) if len(np.unique(y_gt2)) == 2 else np.nan
            # Risk-coverage RMSE (keep closest 50%, 75%, 100%)
            ord_d = np.argsort(dist)
            n_l = len(err)
            rc50 = float(np.sqrt(np.mean(err[ord_d[: max(1, int(0.50 * n_l))]] ** 2)))
            rc75 = float(np.sqrt(np.mean(err[ord_d[: max(1, int(0.75 * n_l))]] ** 2)))
            rc100 = float(np.sqrt(np.mean(err ** 2)))

            for rt in ("LORO", "LOCO", "LOGO"):
                if not ref_thr[rt]:
                    continue
                ff = far_flags[rt][late]
                far_rmse = float(np.sqrt(np.mean(err[ff] ** 2))) if ff.any() else np.nan
                near_rmse = float(np.sqrt(np.mean(err[~ff] ** 2))) if (~ff).any() else np.nan
                rows.append({
                    "dataset": ds, "protocol": prot, "ref_type": rt,
                    "thr_67_mean": round(float(np.mean(ref_thr[rt])), 4),
                    "far_share_pct": round(float(100.0 * ff.mean()), 2),
                    "near_mid_rmse": round(near_rmse, 3) if np.isfinite(near_rmse) else np.nan,
                    "far_rmse": round(far_rmse, 3) if np.isfinite(far_rmse) else np.nan,
                    "spearman_dist_err": round(float(rho), 3),
                    "auroc_top20_err": round(auc_top20, 3) if np.isfinite(auc_top20) else np.nan,
                    "auroc_err_gt_2pp": round(auc_gt2, 3) if np.isfinite(auc_gt2) else np.nan,
                    "rc_rmse_50": round(rc50, 3), "rc_rmse_75": round(rc75, 3), "rc_rmse_100": round(rc100, 3),
                })
            if prot in ("P2", "PT"):
                sub = [r for r in rows if r["dataset"] == ds and r["protocol"] == prot]
                print(
                    f"  {ds:4s} {prot:4s}: rho={rho:+.2f} AUC20={auc_top20:.2f} | "
                    + " | ".join(f"{r['ref_type']}:far={r['far_share_pct']:.0f}%" for r in sub),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "distance_reference_audit.csv", index=False)
    print(f"Step 3B done in {time.time()-t0:.1f}s\n", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    run_batch_level_inference()
    run_distance_reference_audit()
    print(f"R2_EXP03 COMPLETE IN {time.time()-t_all:.1f}s", flush=True)
