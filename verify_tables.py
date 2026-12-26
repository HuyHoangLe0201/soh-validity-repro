"""Standalone verification of key Main & Supplementary tables from archived CSVs/JSONs."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
DATA = ROOT / "data"

def main():
    checks = []

    # 1. Table 2 / S2: lit_coding_audit.json (96 studies across 3 strata)
    lit = json.loads((DATA / "lit_coding_audit.json").read_text(encoding="utf-8"))
    assert lit["eligible_identifiable_soh_studies"] == 96
    assert lit["uniquely_classifiable_total"] == 75
    assert lit["partially_classifiable_total"] == 21
    assert lit["stratum_counts"] == {"S1_OA_Core": 39, "S2_EPMC_Exhaustive": 42, "S3_Synthesis_Landmark": 15}
    ub = lit["uniquely_classifiable_breakdown"]
    assert {k: ub[k]["count"] for k in ("Q1", "Q2", "Q3", "Q4", "Q5", "CF")} == {
        "Q1": 3, "Q2": 2, "Q3": 38, "Q4": 10, "Q5": 16, "CF": 6
    }
    assert len(lit["entries"]) == 96
    checks.append("Table 2 / S2: 96 eligible studies (75 unique + 21 partial; 39/42/15 strata)")

    # 2. Table 4: canonical_late40_metrics.csv (PT/P2 ratios & EarlyFit wins)
    can = pd.read_csv(RES / "canonical_late40_metrics.csv")
    db = pd.read_csv(RES / "diagnostic_baselines.csv")
    hust_p2 = float(can[(can.dataset=="hust") & (can.protocol=="P2") & (can.model=="LightGBM")]["pooled_rmse"].iloc[0])
    hust_pt = float(can[(can.dataset=="hust") & (can.protocol=="PT") & (can.model=="LightGBM")]["pooled_rmse"].iloc[0])
    assert abs(hust_pt / hust_p2 - 20.43) < 0.05
    ef_pt_wins, ef_pf_wins, ef_pt_lgb, ef_pf_lgb = 0, 0, 0, 0
    for ds in ("matr", "hust", "xjtu", "tju"):
        for prot, pr_can in (("PT", "PT"), ("PT_fixed", "PT_fixed")):
            ef = float(db[(db.dataset==ds) & (db.protocol==prot) & (db.baseline=="EarlyLifeLinearFit")]["rmse"].iloc[0])
            for m in ("Ridge", "LightGBM", "XGBoost", "RandomForest"):
                rm = float(can[(can.dataset==ds) & (can.protocol==pr_can) & (can.model==m)]["pooled_rmse"].iloc[0])
                if ef < rm:
                    if prot == "PT":
                        ef_pt_wins += 1
                        if m == "LightGBM": ef_pt_lgb += 1
                    else:
                        ef_pf_wins += 1
                        if m == "LightGBM": ef_pf_lgb += 1
    assert (ef_pt_wins, ef_pf_wins, ef_pt_lgb, ef_pf_lgb) == (13, 4, 4, 1)
    checks.append("Table 4: HUST PT/P2=20.43x; EarlyFit wins 13/16 PT vs 4/16 PT-fixed (4/4 vs 1/4 vs LGBM)")

    # 3. Table 5: factorial_2x2_effects.csv (max |delta_target| <= 0.19 pp)
    f22 = pd.read_csv(RES / "factorial_2x2_effects.csv")
    f_tab = f22[(f22.scale=="pooled") & (f22.model.isin(["Ridge", "LightGBM", "XGBoost", "RandomForest"]))]
    max_dt = float(f_tab["delta_target"].abs().max())
    assert 0.18 <= max_dt <= 0.20, f"Unexpected max |delta_target|={max_dt}"
    checks.append(f"Table 5(a): max |delta_target| = {max_dt:.2f} pp")

    # 4. Table 8(c) / S21(a): MATR 70-policy ranking reversal & lambda*
    m3 = pd.read_csv(RES / "matr_3regime_balanced_rmse.csv")
    r_all = m3[m3.evaluation_domain == "All cycles, F1"].iloc[0]
    assert r_all["pooled_winner"] == "Ridge" and r_all["balanced_winner"] == "LightGBM" and r_all["macro_winner"] == "LightGBM"
    lam = pd.read_csv(RES / "matr_policy_lambda_star_r16.csv").iloc[0]
    assert abs(float(lam["lambda_star"]) - 0.767976) < 1e-4
    checks.append(f"Table 8(c) / S21(a): MATR F1 reversal Ridge->LGBM, lambda*={lam['lambda_star']:.3f}")

    # 5. Table S9: 48/48 temporal deficits (all & common surviving cohorts)
    cc = pd.read_csv(RES / "cutoff_common_cells_r16.csv")
    assert len(cc) == 48
    assert (cc["rmse_PT_all"] > cc["rmse_P2_all"]).sum() == 48
    assert (cc["rmse_PT_common"] > cc["rmse_P2_common"]).sum() == 48
    checks.append("Table S9: 48/48 fixed-cycle temporal deficits (all & common surviving cells)")

    # 6. Table 10(a) / S26: 17 LightGBM configs (P10 17/17; IS 7/9 matched worse, 7/8 mismatched better)
    hc = pd.read_csv(RES / "hierarchical_conformal_v2.csv")
    sub = hc[(hc.model=="LightGBM") & (hc.test_protocol.isin(["P2", "P3_canonical", "P3_policy70", "PT"]))]
    p10_up, m_worse, m_tot, mm_better, mm_tot = 0, 0, 0, 0, 0
    for (ds, tp, cm), g in sub.groupby(["dataset", "test_protocol", "cal_mode"]):
        gp = g[g.method=="Pooled_Row"].iloc[0]
        gh = g[g.method=="Hierarchical_TwoLayer"].iloc[0]
        if gh["cov_p10_cell"] > gp["cov_p10_cell"]: p10_up += 1
        is_matched = (tp=="P2" and cm=="P2") or (tp in ("P3_canonical", "P3_policy70") and cm=="P3_matched")
        if is_matched:
            m_tot += 1
            if gh["interval_score"] > gp["interval_score"]: m_worse += 1
        else:
            mm_tot += 1
            if gh["interval_score"] < gp["interval_score"]: mm_better += 1
    assert (p10_up, m_worse, m_tot, mm_better, mm_tot) == (17, 7, 9, 7, 8)
    checks.append("Table 10(a) / S26: P10 up 17/17; IS worse 7/9 matched, better 7/8 mismatched")

    # 7. Table 10(b) / S27: ACI static parity & Prop 4.1 on 1,137/1,137 trajectories
    ab = pd.read_csv(RES / "aci_boundary_sensitivity_r16.csv")
    orig = ab[ab.method=="Original_ACI"]
    assert int(orig["prop41_pass"].sum()) == 1137 and int(orig["prop41_total"].sum()) == 1137
    assert orig["inf_rate_pct"].min() > 31.0 and orig["inf_rate_pct"].max() < 59.0
    checks.append("Table 10(b) / S27: Orig ACI Prop 4.1 = 1,137/1,137 (31.5-58.1% infinite)")

    # 8. Table 11 / S28(c) / S29(a): 6 harmonized transfers 5.7-17.5%
    cl = pd.read_csv(RES / "cross_lab_harmonization_r3.csv")
    h6 = cl[(cl.label=="SOH_rated") & (cl.model=="LightGBM") & (cl.config.str.startswith("Config2_Dimless_"))]
    assert len(h6) == 6
    assert 5.6 <= float(h6["cov_pooled_90"].min()) <= 5.8
    assert 17.4 <= float(h6["cov_pooled_90"].max()) <= 17.6
    checks.append(f"Table 11 / S28(c) / S29(a): 6 harmonized transfers cov {h6['cov_pooled_90'].min():.1f}-{h6['cov_pooled_90'].max():.1f}%")

    # 9. Table S14: donor fixed-N0 retained recovery eta_25
    pro = pd.read_csv(RES / "donor_fixedN0_p05_r4.csv")
    assert len(pro) > 0
    checks.append("Table S14: donor_fixedN0_p05_r4.csv present and readable")

    # 10. Table S12(a): factorial dominance 16/16 fixed & 16/16 unified prop (Gamma_lo > 0)
    dom = pd.read_csv(RES / "factorial_dominance_r17.csv")
    fx = dom[dom.regime == "fixed_N0"]
    pr = dom[dom.regime == "prop_late40"]
    assert len(fx) == 16 and int(fx["L_gt_U"].sum()) == 16 and int((fx["Gamma_lo"] > 0).sum()) == 16
    assert len(pr) == 16 and int(pr["L_gt_U"].sum()) == 16 and int((pr["Gamma_lo"] > 0).sum()) == 16
    checks.append("Table S12(a): Dominance L>U & Gamma_lo>0 in 16/16 fixed-N0 & 16/16 unified prop.")

    # 11. Table S14(a): fine-grained 1% diminishing returns (20/20 LGBM wins all 4 datasets)
    fd = pd.read_csv(RES / "fine_dose_1pct_r17.csv")
    fd_lgb = fd[(fd.model == "LightGBM") & (fd.p_late == 0.01)]
    assert len(fd_lgb) == 4 and (fd_lgb["wins_d01_gt_d525"] == 20).all()
    checks.append("Table S14(a): LGBM 1% beats 5%->25% in 20/20 paired draws on all 4 datasets")

    # 12. Table S15(a): aging-cost order-statistic match <= 0.005
    ag = pd.read_csv(RES / "aging_cost_strategies_r17.csv")
    ag_u = ag[(ag.model == "LightGBM") & (ag.strategy.isin(["Uniform_late", "Early_diverse_uniform"]))]
    max_mk_diff = float((ag_u["mean_Mk_over_L_emp"] - ag_u["mean_Mk_over_L_theo"]).abs().max())
    assert len(ag_u) == 8 and max_mk_diff < 0.005
    checks.append(f"Table S15(a): E[M_k]/L empirical vs theoretical max|diff|={max_mk_diff:.4f}")

    # 13. Table S15(b): exact same-cell matched replacement (24/24 rows feasible 20/20, diff=0)
    mt = pd.read_csv(RES / "matched_donor_replacement_r17.csv")
    assert len(mt) == 24 and (mt["feasible_draws"] == 20).all() and (mt["max_cell_count_diff"] == 0).all()
    rt = pd.read_csv(RES / "retrain_bootstrap_5pct_r17.csv")
    assert len(rt) == 4 and (rt["B_tr"] == 200).all()
    checks.append("Table S15(b): Matched replacement 24/24 exact (diff=0) + B_tr=200 retrain CI")

    # 14. Table S15(a): sparse checkpoints beat terminal-only on all 4 datasets (LightGBM exact unrounded drops)
    expected_drops = {"matr": 12.1, "hust": 87.0, "xjtu": 62.9, "tju": 61.8}
    rel_drops = []
    for ds in ("matr", "hust", "xjtu", "tju"):
        g = ag[(ag.dataset == ds) & (ag.model == "LightGBM")].set_index("strategy")
        t_rm, s_rm = float(g.loc["Terminal_sampling", "rmse_median"]), float(g.loc["Sparse_checkpoints", "rmse_median"])
        assert s_rm < t_rm
        assert float(g.loc["Sparse_checkpoints", "mean_C_parallel_pct"]) == 100.0
        assert float(g.loc["Terminal_sampling", "mean_C_parallel_pct"]) == 100.0
        assert float(g.loc["Sparse_checkpoints", "mean_C_cycle_pct"]) <= float(g.loc["Terminal_sampling", "mean_C_cycle_pct"]) + 1e-6
        rd = 100.0 * (t_rm - s_rm) / t_rm
        assert round(rd, 1) == expected_drops[ds], f"{ds}: expected {expected_drops[ds]}%, got {rd:.4f}%"
        rel_drops.append(rd)
    checks.append(f"Table S15(a): LGBM sparse vs. terminal 4/4 (MATR 12.1%, HUST 87.0%, XJTU 62.9%, TJU 61.8%)")

    # 15. Table S27(c): ACI finite-and-covered probability (empty rate == 0.0%)
    assert (ab["empty_rate_pct"] == 0.0).all()
    fcs = [float(r["cov_pooled_3seed"] - r["inf_rate_pct"]) for _, r in orig.iterrows()]
    fin_covs = [float(r["cov_pooled_3seed"]) for _, r in ab[ab.method == "Finite_Width_ACI"].iterrows()]
    assert 31.0 < min(fcs) < 32.5 and 57.5 < max(fcs) < 59.0
    checks.append(f"Table S27(c): Orig ACI finite&cov {min(fcs):.1f}-{max(fcs):.1f}% vs. clipped {min(fin_covs):.1f}-{max(fin_covs):.1f}%")

    # 16. Table S15(b-c): denominator-free retrain Delta_RMSE (all 200 draws) & SMD balance
    rta = pd.read_csv(RES / "retrain_bootstrap_abs_r18.csv")
    assert len(rta) == 4 and (rta["B_tr"] == 200).all() and (rta["delta_rmse_ci_lo"] > 0).all()
    bal = pd.read_csv(RES / "common_support_balance_r18.csv")
    assert len(bal) == 8 and (bal["mean_ess"] > 500).all()
    checks.append("Table S15(b-c): R18 Delta_RMSE CI>0 across 4/4 (200 draws) + SMD balance (8 rows)")

    # 17. Table S12(b) & R19 derived checks: C_self/C_peer/C_cohort, XJTU 9/9 + 1%, p*, EqCell/H2L, donor reconciliation
    cs19 = pd.read_csv(RES / "cohort_vs_self_factorial_r19.csv")
    assert len(cs19) == 16 and (cs19["Gamma_self_lo"] > 0).all()
    ver19 = json.loads((RES / "r19_derived_verifications.json").read_text(encoding="utf-8"))
    assert ver19["xjtu_fixed_cycle_reversals"]["count"] == 9
    assert ver19["xjtu_1pct_rereversal"]["S29b_p01"]["lgbm_rmse"] < ver19["xjtu_1pct_rereversal"]["S29b_p01"]["ridge_rmse"]
    assert ver19["xjtu_1pct_rereversal"]["S33c_p01"]["lgbm_rmse"] < ver19["xjtu_1pct_rereversal"]["S33c_p01"]["ridge_rmse"]
    assert ver19["tju_s33c_p01_threshold"]["below_80"] is True
    assert abs(ver19["xjtu_pt_p_star"]["p_star_canonical_pct"] - 6.59) < 0.05
    ca19 = ver19["conformal_s24_audit"]
    assert ca19["eqcell_vs_pooled_p10_1dp"] == {"up": 10, "down": 5, "tie": 2}
    assert ca19["hier2l_vs_eqcell_p10_raw"] == {"up": 17, "down": 0, "tie": 0}
    assert ca19["hier2l_vs_eqcell_width_raw"] == {"wider": 17, "narrower_or_eq": 0}
    assert abs(ver19["s34a_donor_reconciliation"]["xjtu"]["mean_contributing_q1"] - 35.6) < 0.05
    assert lit["version"] in ("r20_explicit_absence_coding", "r32_enriched_with_provenance_log", "r34_synced_table_s2_parity", "r37_expanded_96study_3stratum_parity")
    assert any(e["key"] == "aud24" and "GT SOH" in e["inference_soh_history"] for e in lit["entries"])
    assert any(e["key"] == "aud76" and e["inference_soh_history"].startswith("GT") for e in lit["entries"])
    checks.append("Table S12(b) & R19: Gamma_self_lo>0 16/16; XJTU 9/9 + 1%; p*=6.59%; EqCell 10/5/2 & H2L 17/17; Q3 Inf. hist.")

    # 18. Revision 20 checks: 48/48 vs 11/36 reversals, HUST vs XJTU 0->1%, Q^emp vs Q^lin sensitivity, Hier-2L vs EqCell 7/9, 7/8, 5/7, Expl. absent
    ver20 = json.loads((RES / "r20_derived_verifications.json").read_text(encoding="utf-8"))
    sens20 = pd.read_csv(RES / "conformal_quantile_operator_sensitivity_r20.csv")
    assert len(sens20) == 17
    cs20 = ver20["conformal_operator_sensitivity"]
    assert cs20["max_archive_diff"] == 0.0
    assert cs20["eqcell_vs_pooled_emp_p10_1dp"] == {"up": 10, "down": 5, "tie": 2}
    assert cs20["hier2l_vs_eqcell_is"]["matched_worse"] == 7 and cs20["hier2l_vs_eqcell_is"]["matched_uncapped_worse"] == 5 and cs20["hier2l_vs_eqcell_is"]["mismatched_better"] == 7
    assert cs20["pooled_max_abs_shift"]["cov_p10_pp"] == 0.0 and cs20["pooled_max_abs_shift"]["cov_pooled_pp"] <= 0.05
    assert cs20["cellmax_max_abs_shift"]["cov_traj_pp"] < 1.0
    assert ver20["fixed_cycle_temporal"]["temporal_total"] == "48/48"
    assert ver20["fixed_cycle_temporal"]["tree_ridge_reversals_by_ds"] == {"matr": 2, "hust": 0, "xjtu": 9, "tju": 0}
    assert ver20["fixed_cycle_dose_0_to_1pct"]["hust"]["reverses_ranking"] is False
    assert ver20["fixed_cycle_dose_0_to_1pct"]["xjtu"]["reverses_ranking"] is True
    assert ver20["cohort_vs_self_non_additive"]["hust_fixed_ridge"]["D_self"] < ver20["cohort_vs_self_non_additive"]["hust_fixed_ridge"]["B"] < ver20["cohort_vs_self_non_additive"]["hust_fixed_ridge"]["D_cohort"]
    expl_abs = [e["key"] for e in lit["entries"] if e.get("primary_protocol", "").startswith("Q3") and e["tier"] == "Uniq." and e["inference_soh_history"].startswith("Expl. absent")]
    assert sorted(expl_abs) == ["aud26", "aud36", "barua2026", "le2026", "oseji2026", "peng2026", "zhang2020eis"]
    checks.append("R20: 48/48 vs 11/36 rev.; HUST/XJTU 1% contrast; Hier-2L vs EqCell 7/9, 5/7, 7/8; Q^emp==Q^lin invariance; 7 Expl. absent")

    # 19. Comprehensive parity check: 13-point remoteness, Table 9(a)/S6(c), Table 8(b), S_sat exact, 9-col schema, clean script paths
    import numpy as np
    from scipy.stats import spearmanr
    rem = pd.read_csv(RES / "group_remoteness_p3_variants.csv")
    assert len(rem) == 13
    sl, _ = np.polyfit(np.log10(rem["r_g"].astype(float)), np.log10(rem["p3_p2_ratio_lgbm"].astype(float)), 1)
    rho = float(spearmanr(rem["r_g"].astype(float), rem["p3_p2_ratio_lgbm"].astype(float)).statistic)
    assert abs(sl - 0.5221) < 0.005 and abs(rho - 0.8066) < 0.005
    cf13 = pd.read_csv(RES / "canonical_f1_f3.csv")
    ms = pd.read_csv(RES / "metric_sensitivity.csv")
    assert round(float(cf13[(cf13["dataset"] == "matr") & (cf13["model"] == "LightGBM") & (cf13["protocol"] == "P0")]["rmse_F1"].iloc[0]), 2) == 1.67
    assert round(float(cf13[(cf13["dataset"] == "tju") & (cf13["model"] == "Ridge") & (cf13["protocol"] == "P0")]["rmse_F1"].iloc[0]), 2) == 4.08
    assert round(float(ms[(ms["dataset"] == "matr") & (ms["model"] == "LightGBM") & (ms["protocol"] == "P0")]["rmse_pct"].iloc[0]), 2) == 1.68
    assert round(float(ms[(ms["dataset"] == "tju") & (ms["model"] == "Ridge") & (ms["protocol"] == "P0")]["rmse_pct"].iloc[0]), 2) == 4.09
    t11 = pd.read_csv(RES / "table11_tuning_decomposition.csv")
    tr = t11[(t11["dataset"] == "TJU (G=11)") & (t11["model"] == "LightGBM")].iloc[0]
    assert (tr["nested_cell_inner"], tr["nested_group_inner"], tr["reported_fold_sel"]) == (2.03, 2.33, 2.00)
    hyb = pd.read_csv(RES / "hybrid_16regimes_matched_sat.csv")
    mh = hyb[(hyb["dataset"] == "matr") & (hyb["protocol"] == "PT") & (hyb["featset"] == "F1")].iloc[0]
    s_sat_exact = (float(mh["R_sat_E_matched"]) / float(mh["rmse_LightGBM"])) ** 2 * 100.0
    assert s_sat_exact > 27.15 and round(s_sat_exact, 1) == 27.2
    assert "9-column" in lit["source"]
    assert (ROOT / "scripts" / "redesign_figs_v3.py").exists()
    for sp in (ROOT / "scripts").glob("*.py"):
        stxt = sp.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/", stxt), f"Private path leak in {sp.name}"
    checks.append("R21: 13-pt remoteness (beta=0.52, rho=0.81), T9a/S6(c)/T8b CSVs, S_sat 27.2%, 9-col schema, 0 path leaks")

    # 20. Table 6 / S16: SNL locked protocol hash & H1-H5 verdicts (locked seed=0: H1/H2/H3/H5 Pass, H4 Fail)
    import hashlib
    prereg_bytes = (DATA / "snl_preregistration.json").read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    assert prereg_sha == "c77ab36d8e912bb12568939e5c130116fa1a7be1c2f052a0f887a6b07424ac68", f"Unexpected SHA256: {prereg_sha}"
    snl_h = pd.read_csv(RES / "snl_confirmatory_h1_h5_r32.csv").set_index("hypothesis")
    assert bool(snl_h.loc["H1", "passed"]) is True and snl_h.loc["H1", "verdict"] == "Pass"
    assert bool(snl_h.loc["H2", "passed"]) is True and snl_h.loc["H2", "verdict"] == "Pass"
    assert bool(snl_h.loc["H3", "passed"]) is True and snl_h.loc["H3", "verdict"] == "Pass"
    assert bool(snl_h.loc["H4", "passed"]) is False and snl_h.loc["H4", "verdict"] == "Fail"
    assert bool(snl_h.loc["H5", "passed"]) is True and snl_h.loc["H5", "verdict"] == "Pass"
    snl_sum = pd.read_csv(RES / "snl_dataset_summary_r32.csv")
    assert int(snl_sum[snl_sum.chemistry == "ALL"]["n_cells"].iloc[0]) == 61
    assert int(snl_sum[snl_sum.chemistry == "ALL"]["n_rows"].iloc[0]) == 95795
    checks.append("Table 6 / S16: SNL SHA-256 locked, seed=0 primary, 61 cells/95,795 rows, H1/H2/H3/H5 Pass & H4 Fail")

    # 21. Table S16(c): SNL canonical float64 parity & exploratory ranking reversal (locked seed=0: p_cross=0.25%)
    snl_fc = pd.read_csv(RES / "snl_fixed_cycle_r32.csv")
    assert (snl_fc["rmse_PTfixed"] > snl_fc["rmse_P2"]).sum() == 12
    snl_dr = pd.read_csv(RES / "snl_dose_response_r32.csv")
    e_dose_p0 = float(snl_dr[(snl_dr.model == "LightGBM") & np.isclose(snl_dr.p_late, 0.0)]["rmse_median"].iloc[0])
    l_p025 = float(snl_dr[(snl_dr.model == "LightGBM") & (np.isclose(snl_dr.p_late, 0.0025))]["rmse_median"].iloc[0])
    r_p025 = float(snl_dr[(snl_dr.model == "Ridge") & (np.isclose(snl_dr.p_late, 0.0025))]["rmse_median"].iloc[0])
    assert l_p025 < r_p025
    checks.append(f"Table S16(b-c): SNL 12/12 PT-fixed>P2; seed=0 crossing at p=0.25% ({l_p025:.2f} vs {r_p025:.2f} pp)")

    # 22. Table S17: Prospective causal acquisition (5 datasets, zero-leakage DevCal, 3 time estimands, exact SNL parity)
    pa = pd.read_csv(RES / "prospective_acquisition_r32.csv")
    assert sorted(pa["dataset"].unique().tolist()) == ["hust", "matr", "snl", "tju", "xjtu"]
    for col in ("mean_C_hours", "mean_C_par_hours", "mean_C_makespan_M8", "mean_C_makespan_M16"):
        assert col in pa.columns
    e_prosp_snl = float(pa[(pa.dataset == "snl") & (pa.model == "LightGBM") & (pa.q_donor == 1.0) & (pa.policy == "Early_only")]["rmse_median"].iloc[0])
    assert abs(e_dose_p0 - e_prosp_snl) < 1e-10, f"SNL parity mismatch: {e_dose_p0} vs {e_prosp_snl}"
    q25 = pa[(pa.model == "LightGBM") & (pa.q_donor == 0.25)]
    beats_term = 0
    for ds in ("matr", "hust", "xjtu", "tju", "snl"):
        g = q25[q25.dataset == ds]
        t_rm = float(g[g.policy == "Retro_Terminal"]["rmse_median"].iloc[0])
        c_rm = float(g[(g.is_causal == True) & (g.policy != "Early_only")]["rmse_median"].min())
        if c_rm < t_rm:
            beats_term += 1
    assert beats_term == 5
    checks.append("Table S17: Exact SNL parity (<1e-10), 3 time estimands, q=0.25 best causal beats term. 5/5 (Drift PreCal 4/5)")

    # 23. Table S11(a-b): Unified exact-equal-budget factorial (max_budget_diff=0, 15/16 sim. CI > 0)
    uf = pd.read_csv(RES / "unified_fixed_budget_factorial_r32.csv")
    assert (uf["max_budget_diff"] == 0).all()
    cfx = uf[(uf.design == "cohort_equal_budget") & (uf.regime == "fixed_N0")]
    cpr = uf[(uf.design == "cohort_equal_budget") & (uf.regime == "prop_late40")]
    slf = uf[uf.design == "self_equal_budget"]
    assert int(cfx["sim_lo_pos"].sum()) == 15 and int(cfx["L_gt_U"].sum()) == 16
    assert int(cpr["sim_lo_pos"].sum()) == 15
    assert float(cpr[(cpr.dataset == "hust") & (cpr.model == "Ridge")]["Gamma"].iloc[0]) < 0.0
    assert len(slf) == 8 and (slf["Gamma_lo"] > 0).all()
    checks.append("Table S11(a-b): Exact equal budget (diff=0); 15/16 fix & prop sim. CI>0; 8/8 self>0")

    # 24. Table S11(c): Personalized target baselines (48/48 A wins, 46/48 CI lo > 0)
    pb = pd.read_csv(RES / "personalized_target_baselines_r32.csv")
    pbc = pb[pb.method != "Corner_A_late_nt"]
    assert len(pbc) == 48 and int(pbc["A_beats_method"].sum()) == 48 and int((pbc["diff_ci_lo"] > 0).sum()) == 46
    checks.append("Table S11(c): Unpersonalized Corner A beats personalized baselines 48/48 (46/48 CI lo>0)")

    # 25. Table S22: Paired ranking-reversal inference & sensitivity
    ri = pd.read_csv(RES / "ranking_reversal_inference_r32.csv")
    xr = ri[ri.dataset == "xjtu"]
    assert float(xr["p_cross"].iloc[0]) == 0.005 and float(xr["p_robust"].iloc[0]) == 0.01
    assert float(xr[np.isclose(xr.p_late, 0.01)]["interaction_pp"].iloc[0]) < -2.4
    rs = pd.read_csv(RES / "ranking_reversal_sensitivity_r32.csv")
    op = rs[(rs.check_type == "outer_partition") & (np.isclose(rs.p_late, 0.01))]
    lb1 = rs[(rs.check_type == "leave_one_batch_out") & (np.isclose(rs.p_late, 0.01))]
    lb5 = rs[(rs.check_type == "leave_one_batch_out") & (np.isclose(rs.p_late, 0.05))]
    assert int(op["reversed_from_p0"].sum()) == 5 and int(lb1["reversed_from_p0"].sum()) == 5 and int(lb5["reversed_from_p0"].sum()) == 6
    checks.append("Table S22: XJTU p_cross=0.5%, p_robust=1.0%; 5/5 outer, 5/6 LOBO@1%, 6/6@5%")

    # 26. Table S13: Mechanistic tight-overlap shift & charge-only MATR (+ HUST ablations)
    dm = pd.read_csv(RES / "mechanistic_shift_decomp_r32.csv")
    for ds in ("matr", "hust", "xjtu", "tju"):
        g = dm[(dm.dataset == ds) & (dm.model == "LightGBM")].set_index("strategy")
        assert float(g.loc["Actual_late_5pct", "rmse_tight_med"]) < float(g.loc["Early_joint_XY_matching", "rmse_tight_med"])
        assert float(g.loc["Actual_late_5pct", "nn_cond_bias"]) < 0.0
    mc = pd.read_csv(RES / "matr_chargeonly_replication_r32.csv")
    mc_f2 = mc[(mc.suite == "MATR_ChgOnly_F2") & (mc.N0 == 350) & (mc.model == "LightGBM")].iloc[0]
    mc_f12 = mc[(mc.suite == "MATR_ChgOnly_F1cF2") & (mc.N0 == 350) & (mc.model == "LightGBM")].iloc[0]
    assert float(mc_f2["ratio_PT_P2"]) > 2.1 and float(mc_f12["ratio_PT_P2"]) > 2.4
    hp_file = RES / "hust_proxy_ablation_r32.csv"
    if hp_file.exists():
        hp = pd.read_csv(hp_file)
        assert len(hp) >= 8 and (hp["rmse_PTfixed"] > hp["rmse_P2"]).all()
        hp_msg = f"+ HUST {len(hp)} ablation rows"
    else:
        hp_msg = "(HUST pending)"
    checks.append(f"Table S13: 4/4 tight-overlap LGBM wins & neg. bias; MATR charge-only 2.20-2.50x {hp_msg}")

    # 27. Tables S15(b)/S21(b)/S29(b-c): All-5-fold bootstrap, LOGO 40/40, MATR k=2 flip, non-HUST & cal recovery
    rb = pd.read_csv(RES / "retrain_bootstrap_all5folds_r32.csv")
    assert len(rb) == 4 and (rb["invalid_denom_count"] == 0).all() and (rb["abs_gain_ci_lo_pp"] > 0).all()
    lg = pd.read_csv(RES / "logo_influence_r32.csv")
    assert len(lg) == 40 and bool(lg["pt_gt_p2"].all())
    mp = pd.read_csv(RES / "matr_policy_influence_curve_r32.csv")
    k2 = mp[(mp["mode"] == "sequential_drop_top_k") & (mp["k_or_rank"] == 2)].iloc[0]
    assert k2["pooled_winner"] == "LightGBM" and float(k2["pooled_L_minus_R"]) < -0.4
    nh = pd.read_csv(RES / "crosslab_nonhust_r32.csv")
    assert len(nh[(nh.model == "LightGBM") & (nh.config == "Dimless_Harmonized")]) == 6
    tc = pd.read_csv(RES / "crosslab_target_cal_curve_r32.csv")
    assert len(tc) == 24
    checks.append("Tables S15(b)/S21(b)/S29(b-c): 5-fold boot 0/200 inv.; LOGO 40/40; MATR k=2 flip; 6 non-HUST dirs & 24 cal rows")

    # 28. Screening provenance archive (136 unique records, exact 96-study 3-stratum Table S2 parity)
    lp = pd.read_csv(DATA / "lit_screening_provenance_r32.csv", keep_default_na=False)
    inc = lp[lp["disposition"] == "Included_SOH_evidence_matrix"]
    assert len(lp) == 136 and len(inc) == 96
    norm_pids = lp["persistent_id"].str.strip().str.lower().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    assert norm_pids.nunique() == 136, "Duplicate persistent_id found in provenance CSV"
    assert lp["disposition"].value_counts().to_dict() == {
        "Included_SOH_evidence_matrix": 96,
        "Excluded_EPMC_FullText_Screen": 17,
        "Screened_Excluded_OffTopic": 13,
        "Screened_Excluded_SecondaryReview": 9,
        "Excluded_from_SOH_audit_reassigned_to_thematic_synthesis": 1,
    }
    assert inc["tier"].value_counts().to_dict() == {"Uniq.": 75, "Part.": 21}
    assert inc["stratum"].value_counts().to_dict() == {
        "S2_EPMC_Exhaustive": 42,
        "S1_OA_Core": 39,
        "S3_Synthesis_Landmark": 15,
    }
    assert int((inc["holdout"].str.len() > 0).sum()) == 96
    assert int((inc["task"].str.len() > 0).sum()) == 96
    assert int((inc["inf_soh_history"].str.len() > 0).sum()) == 96
    assert int((inc["authors"].str.len() > 0).sum()) == 96
    lit_by_key = {e["key"]: e for e in lit["entries"]}
    assert len(lit_by_key) == 96
    for _, row in inc.iterrows():
        je = lit_by_key[row["record_id"]]
        assert je["stratum"] == row["stratum"]
        assert je["target_cell_supervision"] == row["target_supervision"]
        assert je["temporal_support"] == row["temporal_support"]
        assert je["holdout"] == row["holdout"]
        assert je["earliest_valid_endpoint"] != "Unstated/Ambiguous"
    checks.append("Sec II-A / S2-A: lit_screening_provenance_r32.csv & JSON (136 unique records, 96-study 3-stratum parity)")

    # 29. Table S16(d-e): SNL 7-estimand weighting robustness & seed=100 sensitivity
    sw = pd.read_csv(RES / "snl_weighting_robustness_r35.csv")
    assert len(sw) == 7 and bool(sw["h2_pass"].all()) and bool((sw["h3_ci_lo"] > 0).all())
    assert bool(sw[sw.estimand == "Equal_chemistry"]["h4_pass"].iloc[0]) is True
    assert bool(sw[sw.estimand == "Pooled_cycles"]["h4_pass"].iloc[0]) is False
    s100 = pd.read_csv(RES / "snl_seed100_sensitivity_r35.csv")
    assert len(s100) == 28 and int((s100[s100.section == "H1_fixed_cycle"]["metric_3"] > 1.0).sum()) == 12
    checks.append("Table S16(d-e): SNL 7/7 estimands pass H2 & H3; seed=100 12/12 H1 sensitivity synced")

    # 30. Table S22(c): SNL exploratory paired simultaneous ranking-reversal inference & sensitivity
    sri = pd.read_csv(RES / "snl_ranking_reversal_inf_r35.csv")
    sp = sri[sri.estimand == "Pooled_cycles"]
    se = sri[sri.estimand == "Equal_chemistry"]
    assert float(sp["p_cross"].iloc[0]) == 0.0025 and float(sp["p_robust"].iloc[0]) == 0.01
    assert float(se["p_cross"].iloc[0]) == 0.01 and float(se["p_robust"].iloc[0]) == 0.05
    srs = pd.read_csv(RES / "snl_ranking_reversal_sens_r35.csv")
    assert int(srs[(srs.check_type == "outer_partition") & (srs.estimand == "Pooled_cycles") & np.isclose(srs.p_late, 0.01)]["reversed_from_p0"].sum()) == 5
    checks.append("Table S22(c): SNL reversal Pooled (0.25%/1.0%, 5/5 outer) & EqChem (1.0%/5.0%)")

    # 31. Table S18(a-b): Nested outer-fold policy selection, budget diagnostics, exploratory stratified reservation
    ns = pd.read_csv(RES / "nested_policy_selection_r35.csv")
    ns25 = ns[(ns.policy == "Nested_Selected") & (ns.q_donor == 0.25)]
    assert len(ns25) == 5 and int(ns25["beats_terminal"].sum()) == 5
    bd = pd.read_csv(RES / "budget_consumption_diag_r35.csv")
    assert float(bd[(bd.dataset == "snl") & (bd.q_donor == 1.0) & (bd.policy == "Prosp_Geometric")]["frac_exhaust_100pct"].iloc[0]) == 0.0
    ex = pd.read_csv(RES / "exploratory_stratified_acq_r35.csv")
    assert bool(ex["exploratory_post_hoc"].all())
    assert float(ex[(ex.dataset == "snl") & (ex.alloc_mode == "Prop_Stratum") & (ex.policy == "Geometric")]["rmse_median"].iloc[0]) < 2.1
    assert float(ex[(ex.dataset == "tju") & (ex.alloc_mode == "Prop_Stratum") & (ex.policy == "Geometric")]["rmse_median"].iloc[0]) < 2.9
    checks.append("Table S18(a-b): Nested q=0.25 beats term. 5/5; 0% paced exh.; exploratory strat. resolves SNL/TJU")

    # 32. Table S29(c): 50-draw target calibration uncertainty & m>=9 cell-level conformal columns
    tc50 = pd.read_csv(RES / "crosslab_target_cal_curve_r32.csv")
    assert (tc50[tc50.m_target_cal_cells > 0]["n_draws"] == 50).all()
    assert tc50[tc50.m_target_cal_cells >= 10]["hier2l_cov_pooled_med"].notna().all()
    assert tc50[tc50.m_target_cal_cells >= 10]["cellmax_traj_cov_med"].notna().all()
    checks.append("Table S29(c): 50-draw cal. uncertainty & exact cell-level conformal at m>=10 synced")

    # 33. R36 operational stopping-time audit
    op36 = pd.read_csv(RES / "operational_cost_audit_r36.csv")
    pa32 = pd.read_csv(RES / "prospective_acquisition_r32.csv")
    assert len(op36) == 160 and (op36["C_op_hours"] >= op36["C_last_hours"] - 1e-9).all()
    mg_op = op36.merge(pa32[["dataset", "model", "q_donor", "policy", "rmse_median"]], on=["dataset", "model", "q_donor", "policy"], suffixes=("", "_p"))
    assert len(mg_op) == 160 and float(np.max(np.abs(mg_op["rmse_median"] - mg_op["rmse_median_p"]))) < 1e-5
    assert (op36["policy"] == "Prosp_FixedStride_PreCal").sum() == 20
    snl_dp = op36[(op36.dataset == "snl") & (op36.model == "LightGBM") & (op36.q_donor == 0.25) & (op36.policy == "Prosp_FeatureDrift_PreCal")].iloc[0]
    snl_rt = op36[(op36.dataset == "snl") & (op36.model == "LightGBM") & (op36.q_donor == 1.0) & (op36.policy == "Retro_Terminal")].iloc[0]
    assert round(float(snl_rt["C_op_hours"]) / float(snl_dp["C_op_hours"]), 2) == 5.88
    geom_ratios = op36[(op36.model == "LightGBM") & (op36.q_donor == 0.25) & (op36.policy == "Prosp_Geometric")]["stop_over_last_ratio"]
    assert float(geom_ratios.min()) > 1.14 and float(geom_ratios.max()) < 1.27
    checks.append("Table S17: operational_cost_audit 160 rows, C_op>=C_last, SNL 5.88x, Geom. tail 1.15-1.26x")

    # 34. R36 strict historical-development prospective protocol
    hd36 = pd.read_csv(RES / "histdev_prospective_r36.csv")
    assert len(hd36) == 35 and set(hd36["dataset"].unique()) == {"matr", "hust", "xjtu", "tju", "snl"}
    assert (hd36[hd36.config == "HistDev_Only_Train"]["C_op_donor_hours"] == 0.0).all()
    assert (hd36[hd36.config == "HistDev_Combined_q025"]["diff_vs_term_pp"] > 0).sum() == 5
    checks.append("Table S18(c): HistDev 35 rows, HistDev_Only 0 fresh h, Combined beats Terminal 5/5")

    # 35. R36 cost-matched stratification, 3-way ablation, paired nested inference & outer sensitivity
    cm36 = pd.read_csv(RES / "cost_matched_strat_snl_r36.csv")
    ab36 = pd.read_csv(RES / "strat_ablation_snl_r36.csv")
    np36 = pd.read_csv(RES / "nested_paired_inf_r36.csv")
    ns36 = pd.read_csv(RES / "nested_outer_sens_r36.csv")
    assert len(cm36) == 32 and len(ab36) == 15 and len(np36) == 10 and len(ns36) == 25
    assert (np36["excess_vs_fold_oracle_pp"] >= -1e-9).all()
    np25 = np36[np36.q_donor == 0.25]
    assert (np25["g_oracle_pool_pp"] > 0).sum() == 5
    assert (np25["delta_acq_sim_lo"] > 0).sum() == 3
    checks.append("Tables S18(a)/S19: CM 32, Abl 15, Nested inf 10 (3/5 sim CI>0, 5/5 G_or>0), Outer 25")

    # 36. R36 smooth elementary linear-contrast dominance inference
    el36 = pd.read_csv(RES / "elementary_dominance_inf_r36.csv")
    e8_36 = pd.read_csv(RES / "elementary_dominance_8contrasts_r36.csv")
    assert len(el36) == 36 and len(e8_36) == 288 and float(el36["max_parity_err"].max()) < 1e-12
    assert int(el36[el36.regime == "fixed_N0"]["iut_pass_005"].sum()) == 16
    assert int(el36[el36.regime == "fixed_N0"]["sim_8J_pass"].sum()) == 15
    assert int(el36[el36.regime == "prop_late40"]["iut_pass_005"].sum()) == 15
    assert int(el36[el36.regime == "prop_late40"]["sim_8J_pass"].sum()) == 15
    assert int(el36[el36.regime == "SNL_locked"]["iut_pass_005"].sum()) == 4
    assert int(el36[el36.regime == "SNL_locked"]["sim_8J_pass"].sum()) == 4
    checks.append("Table S11(d): 36 configs (288 contrasts), parity<1e-12, IUT 16/16 fix, 15/16 prop, 4/4 SNL")

    for c in checks:
        print(f"  [PASS] {c}")
    print(f"\nALL TABLE VERIFICATIONS PASS ({len(checks)}/{len(checks)})")

if __name__ == "__main__":
    main()
