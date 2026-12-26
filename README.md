# Evaluation Validity in Battery State-of-Health Estimation: Critical Review and Controlled Study of Degradation-Stage Coverage

Companion reproducibility archive for the IEEE Access Topical Review.

## Authors
Huy Hoang Le (3), Quang Tan Nguyen (1), Phi Long Nguyen (1,2), Van Quang Binh Ngo (4), Nguyen Khanh Quang (5), and Kim-Anh Nguyen (5,*, nkanh@dut.udn.vn).

1. Center for Environmental Intelligence, VinUniversity, Ha Noi 100000, Vietnam
2. School of Electrical and Electronic Engineering, Ha Noi University of Industry, Ha Noi 100000, Vietnam
3. R&D Department, PowerMore Ltd., Da Nang 550000, Vietnam
4. Faculty of Physics, University of Education, Hue University, Hue, Vietnam
5. Faculty of Electrical Engineering, University of Science and Technology, The University of Danang, Da Nang 550000, Vietnam

## Funding
This work was supported by the Center for Environmental Intelligence, VinUniversity, under Grant `VUNI.CEI.FS_0014`.

## Quick Verification
Run the standalone verification script against the archived CSVs and literature audit JSON (no dataset download required):

```bash
python verify_tables.py
```

Expected output: `ALL TABLE VERIFICATIONS PASS (36/36)` (covering all base tables plus pre-specified-`seed=0` SNL confirmation, 7-estimand weighting robustness, `seed=100` sensitivity, zero-leakage prospective acquisition with explicit online stopping-time cost and 3 separated time estimands, smooth 8-contrast Berger IUT dominance inference, nested outer-fold policy selection with paired CIs and 5-seed outer sensitivity, disjoint `HistDev` reuse, budget-consumption diagnostics & SNL cost-matched stratification with `2x2x2` mechanism ablation, unified exact-equal-budget factorials, personalized baselines, XJTU & exploratory SNL ranking-reversal inference, mechanistic shift, charge-only MATR, HUST proxy ablations, all-five-fold retraining bootstrap, LOGO/MATR influence curves, non-HUST cross-laboratory transfer, 50-draw target calibration recovery, and screening provenance).

## Release Note
After pushing this synchronized archive to GitHub, create an immutable release tag (for example, `v1.0.0-submission`) matching the submitted IEEE Access Topical Review so reviewers can resolve the exact commit, scripts, and outputs cited in the manuscript and Supplementary Material.

## Key Methodological Notes
- **Target-history factorial effect**: In the primary 2x2 proportional factorial (`results/factorial_2x2_effects.csv`), adding early target-cell history shifts RMSE by at most `0.19 pp` in absolute magnitude (superseding earlier draft notes mentioning `0.08 pp`).
- **Factorial provenance & dominance**: `results/fixed_cycle_temporal.csv` (seed 100 for `A, D`) and `results/fixed_c_complete.csv` (P2 seed 0 for `B, C`) populate Table S9(b); `results/factorial_2x2_effects.csv` (2-seed `cell_folds` 100–101) populates Table S10(d); `results/factorial_dominance_r17.csv` recomputes all four corners on a unified outer partition (seed 100 fixed-N0, P2 seed 0 proportional late-40%) for all dominance margins `Gamma` and marginal 95% cluster-bootstrap CIs in Table S12(a).
- **Online ACI boundary convention**: `results/aci_reconciled_r3.csv` (Table 10(b), Table S27(a–b)) implements finite-width rolling-buffer ACI (`alpha_t` clipped to `[0.001, 0.999]`, `W=200` rolling quantile cap, `0.0%` infinite intervals). `results/aci_boundary_sensitivity_r16.csv` (Table S27(c)) compares this directly against unclipped Gibbs-Candes ACI, which satisfies Proposition 4.1 on `1,137/1,137` cell-seed trajectories (`88.7–89.9%` pooled coverage) coinciding with infinite intervals on `31.5–58.1%` of post-cutoff cycles (`0.0%` empty; `31.7–58.4%` finite-and-covered vs. `53.0–73.7%` clipped).
- **Sparse checkpoints vs. terminal-only sampling**: From `results/aging_cost_strategies_r17.csv`, at equal 5% observation budget, equal donor count, equal `C_parallel = 100%`, and equal or lower `C_cycle`, sparse checkpoints reduce LightGBM RMSE relative to terminal-only sampling by `12.1%` (MATR), `87.0%` (HUST), `62.9%` (XJTU; recovery `-5.7%` to `88.1%`), and `61.8%` (TJU). For ridge regression, sparse checkpoints improve HUST (`+11.9%`) and XJTU (`+14.1%`) yet worsen MATR (`4.13` to `4.97 pp`) and TJU (`7.41` to `8.29 pp`).
- **Retraining bootstrap & balance diagnostics**: `results/retrain_bootstrap_abs_r18.csv` adds denominator-free absolute `Delta_RMSE = RMSE(E_n) - RMSE(p=5%)` across all `200/200` fold-0 replicates (no exclusions; 4 MATR draws failed `E_n - F_N > 1e-6 pp` for ratio recovery). `results/common_support_balance_r18.csv` reports pre/post standardized mean differences (SMD) and ESS for the retrospective Exp 6 diagnostic matching analysis.
- **Common-cell cutoff survivorship**: `results/cutoff_common_cells_r16.csv` reproduces `results/fixed_cycle_temporal.csv` (`max|diff|=0.000000 pp`) and evaluates the intersection of cells surviving all three cutoffs per dataset (`48/48` temporal deficits preserved).
- **Linear policy-weighting mixture**: `results/matr_policy_lambda_star_r16.csv` records the exact unrounded reversal point `lambda* = 0.767976` (`0.77`) between cycle-frequency and uniform policy weights on MATR P3-Policy-LOGO (All cycles, F1).
- **Literature evidence matrix**: `data/lit_coding_audit.json` (`version: r37_expanded_96study_3stratum_parity`) archives the 9-column multi-dimensional coding (adding `inference_soh_history` and `stratum`) for all 96 eligible identifiable primary lithium-ion SOH studies across three mutually exclusive strata: Stratum 1 original OA core (`39` studies: `29` unique + `10` partial, from a 60-record convenience screen with 1 reassigned synthetic-profile study `aud21` and 20 legacy unarchived unclassifiable records), Stratum 2 exhaustive 2020–2026 Europe PMC full-text OA expansion (`42` studies: `31` unique + `11` partial, from 73/73 hits after 14 Stratum-1 overlaps and 17 full-text exclusions), and Stratum 3 peer-reviewed landmark and validation-audit core (`15` unique studies). Totals: `75` uniquely classifiable (`3 Q1, 2 Q2, 38 Q3, 10 Q4, 16 Q5, 6 CF`) plus `21` partially classifiable. Independently, `data/lit_screening_provenance_r32.csv` archives `136` unique persistent-ID records (`96` coded + `1` `aud21` + `17` EPMC exclusions + `22` retained non-duplicate OpenAlex supplemental non-SOH/review records; `zhu2022`, `lu2023`, and `ma2022` were promoted into Strata 2 or 3). The `38` Q3 studies separate verified explicit absence (`Expl. absent`, `7` studies: `aud26`, `aud36`, `zhang2020eis`, `le2026`, `barua2026`, `peng2026`, `oseji2026`) from unreported history (`None rep.`, `25` studies), ground-truth past SOH (`GT`, `2` studies: `aud24`, `aud76`), predicted-prior/unstated (`aud30`), and unstated (`3` studies: `aud18`, `aud22`, `aud44`). Single-team verified coding; independent dual-coder reliability is noted as a limitation.
- **Target-cell vs. target-cohort factorial (Table S12(b))**: `results/cohort_vs_self_factorial_r19.csv` separates individualized target-cell early history (`C_self`, `D_self`) from co-held-out peer cells (`C_peer`, `D_peer`) and the combined cohort (`C_cohort`, `D_cohort`); `Gamma_self_lo > 0` holds in `16/16` comparisons (`8/8` fixed-N0, `8/8` proportional). History effects are non-additive (e.g., HUST fixed-N0 ridge: `B=3.51`, `D_self=3.48`, `D_peer=3.82`, `D_cohort=3.76 pp`; TJU fixed-N0 LightGBM: `B=6.24`, `D_self=6.12`, `D_peer=5.86`, `D_cohort=5.95 pp`).
- **Conformal operator sensitivity & synthesis checks**: `results/conformal_quantile_operator_sensitivity_r20.csv` and `results/r20_derived_verifications.json` document `Q_w^emp` (EqCell, Hier-2L) versus `Q^lin` (Pooled, CellMax) and confirm exact order-statistic sensitivity (`method="inverted_cdf"`): Pooled max `|emp - lin|` is `0.02 pp` coverage, `0.00 pp` P10, `0.005 pp` width, `0.003 pp` IS; CellMax max `|emp - lin|` is `0.37 pp` macro, `0.77 pp` traj (`MATR P3-Pol-5F` `91.85->91.11%`, `TJU P2` `93.85->93.08%`), `0.656 pp` width, `0.655 pp` IS. All directional counts remain invariant (`EqCell vs. Pooled` P10 `10/5/2`; `Hier-2L vs. EqCell` and `vs. Pooled` IS `7/9` matched worse, `5/7` uncapped matched worse, `7/8` mismatched better). They also verify `48/48` temporal deficits vs. `11/36` point-estimate tree–ridge reversals (`MATR 2/9`, `HUST 0/9`, `XJTU 9/9`, `TJU 0/9`) and the `0%->1%` contrast (`HUST LGBM 8.90->1.45` with Ridge staying ahead vs. `XJTU LGBM 5.12->2.52` reversing Ridge `3.27->3.22`).

### Extended Confirmatory, Prospective, and Inference Suite (Tables 5a, 6, S11, S13, S16--S19, S22, S29, Fig. S3, Algorithm S2)
- **Pre-specified SNL fifth confirmatory benchmark (`Table 6`, `Table S16`, `seed=0` primary)**: Specified before downloading Zenodo `BatteryLife_Processed` `SNL.zip` (`data/snl_preregistration.json`, SHA-256 `c77ab36d8e912bb12568939e5c130116fa1a7be1c2f052a0f887a6b07424ac68`; local timestamp/hash establishes artifact integrity, while third-party time-stamping requires an immutable public release). Canonical float64 round-trip reloading eliminates CSV drift (`5.451101 pp` parity across Tables S16/S17). Passes `4/5` hypotheses (`H1`, `H2`, `H3`, `H5`); `H4` is **Fail** (retrospective sparse `1.99 <` terminal `2.62 pp`, supported; full-pool causal `3.41--3.58 pp`, failed). Harmonized `seed=100` sensitivity sits in `results/snl_seed100_sensitivity_r35.csv`; 7-estimand weighting robustness (`results/snl_weighting_robustness_r35.csv`) passes H2 & H3 on all `7/7` estimands (H4 passes Equal-cells, Equal-chemistry, Equal-groups, NCA-only).
- **Zero-leakage causal prospective replay & explicit online stopping-time cost (`Table S17`, `Algorithm S2`)**: `results/prospective_acquisition_r32.csv` and `results/operational_cost_audit_r36.csv` use strictly disjoint 2-half out-of-donor `DevCal` and separate cumulative cycler-channel occupancy (`C_last` and explicit online stopping-time `C_op`), unlimited-parallel duration (`mean_C_par_hours`), and `M`-channel makespan lower bounds (`M=8, 16`). At `q=0.25`, fixed `Drift PreCal` cuts SNL operational occupancy `5.88x` (`26,067` vs. `153,210` cell-h; `C_last` `5.92x`; unlimited-parallel `1.40x`), while `Geometric` adds `15–26%` hidden tail cycling above `C_last`.
- **Nested policy selection, disjoint `HistDev` reuse & cost-matched stratification (`Tables S18--S19`, `Fig. S3`)**: `scripts/exp_r35_nested_and_strat_acq.py` and `scripts/exp_r36_prospective_operational_suite.py` yield paired nested selection CIs and 5-seed outer sensitivity (`3/5` clear gains, `2/5` ties, `5/5` medians below terminal), disjoint historical-development reuse (`results/histdev_prospective_r36.csv`: rivals fresh campaigns on `4/5` benchmarks), budget-consumption diagnostics (`0.0%` paced runs exhaust global budget), and SNL cost-matched stratification with `2x2x2` mechanism ablation (`results/cost_matched_strat_snl_r36.csv`, `results/strat_ablation_snl_r36.csv`: within-stratum horizon extension drives most gains).
- **Unified exact-equal-budget factorial, smooth 8-contrast IUT & personalized baselines (`Main Table 5a`, `Table S11`)**: `results/unified_fixed_budget_factorial_r32.csv` (`max_budget_diff=0`; `15/16` fixed-`N0` and `15/16` proportional simultaneous 95% CIs > 0; honest HUST Ridge `prop_late40` exception `-0.538` and XJTU Ridge `fixed_N0` borderline `+0.180`), `results/elementary_dominance_inf_r36.csv` (smooth 8-contrast Berger IUT passes `16/16` fixed-`N0`, `15/16` proportional, and `4/4` SNL), and `results/personalized_target_baselines_r32.csv` (`48/48` Corner A wins, `46/48` CI lower bounds > 0).
- **Paired ranking-reversal inference (`Table S22`)**: XJTU (`results/ranking_reversal_inference_r32.csv`: `p_cross=0.5%`, `p_robust=1.0%`, `I(1%)=-2.412 pp [-2.829,-1.947]`; `5/5` outer, `5/6` LOBO@1%, `6/6`@5%) plus exploratory SNL (`scripts/exp_r35_snl_weighting_and_reversal.py`, `results/snl_ranking_reversal_inf_r35.csv`, `results/snl_ranking_reversal_sens_r35.csv`: Pooled `0.25%`/`1.0%`, Equal-chemistry `1.0%`/`5.0%`, `5/5` outer, `2/3` LOCO, `3/3` LOTO).
- **Mechanistic shift & charge-only/proxy ablations (`Table S13`)**: `results/mechanistic_shift_decomp_r32.csv`, `results/matr_chargeonly_replication_r32.csv`, and `results/hust_proxy_ablation_r32.csv`.
- **All-five-fold bootstrap, LOGO, MATR curve, non-HUST transfer & 50-draw calibration (`Tables S15(b), S21(b), S29(b--c)`)**: `results/retrain_bootstrap_all5folds_r32.csv`, `results/logo_influence_r32.csv`, `results/matr_policy_influence_curve_r32.csv`, `results/crosslab_nonhust_r32.csv`, `results/crosslab_target_cal_curve_r32.csv` (50 draws + exact cell-level conformal at `m>=10`), and `data/lit_screening_provenance_r32.csv`.

## Complete Paper-to-Script & Output Mapping

### Main Tables (Tables 1–13)
| Main Table | Primary Script(s) | Output File(s) |
|---|---|---|
| Table 1 (Prior-review positioning) | Thematic synthesis (manual) | Manuscript bibliography |
| Table 2 (Evaluation questions Q1–Q5, CF) | Audit coding | `data/lit_coding_audit.json`, `data/lit_screening_provenance_r32.csv` |
| Table 3 (Six public datasets incl. SNL) | Dataset preprocessing | `src/harness.py`, `results/snl_dataset_summary_r32.csv` |
| Table 4 (Canonical late-life RMSE) | `scripts/exp01_audit_and_canonical.py`, `scripts/exp04_stats_baselines_mechanisms_crosslab.py` | `results/canonical_late40_metrics.csv`, `results/diagnostic_baselines.csv` |
| Table 5 (Factorial & matched-size controls) | `scripts/exp02_factorial_matched_and_dose.py`, `scripts/r3_exp02_reconcile.py`, `scripts/exp_r32_p0_3_unified_factorial_and_pers.py`, `scripts/exp_r36_elementary_dominance_inf.py` | `results/factorial_2x2_effects.csv`, `results/late40_multiseed_controls_all.csv`, `results/late40_multiseed_dose_all_r3.csv`, `results/unified_fixed_budget_factorial_r32.csv`, `results/elementary_dominance_inf_r36.csv` |
| Table 6 (Pre-specified SNL confirmatory) | `scripts/exp_r32_p0_1_snl_confirmatory.py` | `results/snl_confirmatory_h1_h5_r32.csv`, `data/snl_preregistration.json` |
| Table 7 (Saturation & residual hybrids) | `scripts/r2_exp02_hybrid16_survivorship_tju.py` | `results/hybrid_16regimes_matched_sat.csv`, `results/prop3_saturation_diagnostics.csv` |
| Table 8 (Stats, tuning gap, MATR 70-policy) | `scripts/exp04_stats_baselines_mechanisms_crosslab.py`, `scripts/compute_balanced_rmse.py`, `scripts/exp_r16_aci_and_controls.py` | `results/stat_canonical_reconciled.csv`, `results/table11_tuning_decomposition.csv`, `results/matr_3regime_balanced_rmse.csv`, `results/matr_policy_lambda_star_r16.csv` |
| Table 9 (Feature/label validity & Q0) | `scripts/run_tabular_experiments.py`, `scripts/r2_exp02_hybrid16_survivorship_tju.py` | `results/canonical_f1_f3.csv`, `results/predict_q0_from_f1.csv`, `results/xjtu_q0_and_tju_qnom_audit.csv` |
| Table 10 (Hier. conformal & finite-width ACI) | `scripts/r2_exp04_fast_aci_xcal.py`, `scripts/r3_exp02_reconcile.py` | `results/hierarchical_conformal_v2.csv`, `results/aci_reconciled_r3.csv` |
| Table 11 (Cross-lab harmonization) | `scripts/r3_exp02_reconcile.py` | `results/cross_lab_harmonization_r3.csv`, `results/cross_lab_transfer.csv` |
| Table 12 (Ten-issue critical synthesis) | Cross-study synthesis | Synthesizes Tables 4–11 & S2–S29 |
| Table 13 (Two-tier reporting recommendations) | Evidence-based synthesis | Synthesizes Sections II–VIII |

### Supplementary Tables (Tables S1–S29)
| Supp. Table(s) | Primary Script(s) | Output File(s) |
|---|---|---|
| Table S1 (Features, models, configs, protocol dict., endpoint provenance) | Pipeline configuration | `src/harness.py`, `src/rankexp.py` |
| Table S2 (96-study three-stratum evidence matrix, Parts 1–3) | Audit coding | `data/lit_coding_audit.json`, `data/lit_screening_provenance_r32.csv` |
| Table S3 (Validity threat map & 2013–2026 review comparison) | Thematic synthesis | `src/harness.py`, manuscript bibliography |
| Table S4 (NASA ref. & condensed block-split summary; full sweep archived) | `scripts/run_tabular_experiments.py`, `scripts/run_strengthen_experiments.py` | `results/canonical_late40_metrics.csv`, `results/block_size_curve_nasa.csv`, `results/block_split_all5.csv` |
| Table S5 (Condensed row-alignment, common-row & F1+ indexing audit) | `scripts/exp01_audit_and_canonical.py`, `scripts/check_f1p_f2p_causal_eligibility.py` | `results/table_s22_row_alignment_audit.csv`, `results/common_row_sensitivity.csv`, `results/f1p_indexing_check.csv` |
| Table S6 (Macro-cell RMSE, train-share sweep & condensed multi-metric errors) | `scripts/run_tabular_experiments.py`, `scripts/run_q1_round2_tabular.py` | `results/canonical_late40_metrics.csv`, `results/metric_sensitivity.csv` |
| Tables S7–S8 (Extended/tuned neural architectures & 3-seed stability) | `scripts/run_tabular_experiments.py`, `scripts/run_q1_round2_tabular.py` | `results/canonical_late40_metrics.csv` |
| Table S9 (Fixed-cycle cutoffs, 4-corner restoration & neural PT-fixed) | `scripts/run_tabular_experiments.py`, `scripts/run_q1_round2_tabular.py`, `scripts/exp_r16_aci_and_controls.py` | `results/fixed_cycle_temporal.csv`, `results/fixed_c_complete.csv`, `results/cutoff_common_cells_r16.csv` |
| Table S10 (Range stratification, Q2 offset, matched-size & unequal-budget factorial) | `scripts/run_tabular_experiments.py`, `scripts/exp02_factorial_matched_and_dose.py` | `results/prop3_saturation_diagnostics.csv`, `results/late40_multiseed_controls_all.csv`, `results/factorial_2x2_effects.csv` |
| Table S11 (Unified exact-equal-budget factorial, pers. baselines & 8-contrast IUT) | `scripts/exp_r32_p0_3_unified_factorial_and_pers.py`, `scripts/exp_r36_elementary_dominance_inf.py` | `results/unified_fixed_budget_factorial_r32.csv`, `results/personalized_target_baselines_r32.csv`, `results/elementary_dominance_inf_r36.csv`, `results/elementary_dominance_8contrasts_r36.csv` |
| Table S12 (Dominance $\Gamma$, cohort vs. self factorial & 16-regime hybrids) | `scripts/exp_r17_pnas_insights.py`, `scripts/diag_r19_cohort_and_checks.py`, `scripts/r2_exp02_hybrid16_survivorship_tju.py` | `results/factorial_dominance_r17.csv`, `results/cohort_vs_self_factorial_r19.csv`, `results/hybrid_16regimes_matched_sat.csv` |
| Table S13 (Shift decomp., survivorship audit, charge-only & HUST ablations) | `scripts/exp_r32_p1_5_mechanistic_shift.py`, `scripts/exp_r32_p1_6_chargeonly_hust_ablation.py`, `scripts/r2_exp02_hybrid16_survivorship_tju.py` | `results/mechanistic_shift_decomp_r32.csv`, `results/survivorship_common_support_audit.csv`, `results/matr_chargeonly_replication_r32.csv`, `results/hust_proxy_ablation_r32.csv` |
| Table S14 (Unified dose–response, donor diversity & 5-outer-partition) | `scripts/exp02_factorial_matched_and_dose.py`, `scripts/exp_r17_pnas_insights.py`, `scripts/r3_exp01_donor_and_ci.py`, `scripts/r4_exp01_stats_and_outer.py` | `results/late40_multiseed_dose_all_r3.csv`, `results/fine_dose_1pct_r17.csv`, `results/donor_late40_p05_r4.csv`, `results/donor_fixedN0_p05_r4.csv`, `results/outer_partition_summary_r4.csv` |
| Table S15 (Aging costs, matched replacement, 5-fold bootstrap & common support) | `scripts/exp_r17_pnas_insights.py`, `scripts/diag_r18_balance_and_abs.py`, `scripts/exp_r32_p1_7_rigor_logo_crosslab.py` | `results/aging_cost_strategies_r17.csv`, `results/matched_donor_replacement_r17.csv`, `results/retrain_bootstrap_abs_r18.csv`, `results/retrain_bootstrap_all5folds_r32.csv`, `results/common_support_balance_r18.csv` |
| Table S16 (SNL pre-specified protocol, H1–H5, weighting & seed=100) | `scripts/exp_r32_p0_1_snl_confirmatory.py`, `scripts/exp_r35_snl_weighting_and_reversal.py` | `results/snl_*_r32.csv`, `results/snl_weighting_robustness_r35.csv`, `results/snl_seed100_sensitivity_r35.csv`, `data/snl_preregistration.json`, `data/SNL_IMPLEMENTATION_CHANGELOG.md` |
| Table S17 (Prospective/cross-fit acquisition & operational cost) | `scripts/exp_r32_p0_2_prospective_acq.py`, `scripts/exp_r36_prospective_operational_suite.py` | `results/prospective_acquisition_r32.csv`, `results/operational_cost_audit_r36.csv` |
| Table S18 (Nested paired inf., budget diag., expl. strat. & HistDev) | `scripts/exp_r35_nested_and_strat_acq.py`, `scripts/exp_r36_prospective_operational_suite.py` | `results/nested_policy_selection_r35.csv`, `results/nested_paired_inf_r36.csv`, `results/budget_consumption_diag_r35.csv`, `results/exploratory_stratified_acq_r35.csv`, `results/histdev_prospective_r36.csv` |
| Table S19 (SNL cost-matched stratification & 2×2×2 ablation) | `scripts/exp_r36_prospective_operational_suite.py` | `results/cost_matched_strat_snl_r36.csv`, `results/strat_ablation_snl_r36.csv` |
| Table S20 (Diagnostic baselines, power floor, Holm & batch sign-flip) | `scripts/exp04_stats_baselines_mechanisms_crosslab.py`, `scripts/r2_exp03_stats_batch_and_distance.py` | `results/diagnostic_baselines.csv`, `results/stat_canonical_reconciled.csv`, `results/stat_batch_corr_sensitivity.csv`, `results/empirical_batch_level_inference.csv` |
| Table S21 (MATR 70-policy ranking/influence/remedies & TJU label sensitivity) | `scripts/compute_balanced_rmse.py`, `scripts/exp_r32_p1_7_rigor_logo_crosslab.py`, `scripts/exp04_stats_baselines_mechanisms_crosslab.py` | `results/matr_3regime_balanced_rmse.csv`, `results/matr_batch_policy_breakdown.csv`, `results/matr_policy_influence_curve_r32.csv`, `results/matr_policy_remedies.csv`, `results/tju_p3_11groups_diffs.csv` |
| Table S22 (Paired reversal inference, LOBO & expl. SNL) | `scripts/exp_r32_p0_4_ranking_reversal_inf.py`, `scripts/exp_r35_snl_weighting_and_reversal.py` | `results/ranking_reversal_inference_r32.csv`, `results/ranking_reversal_sensitivity_r32.csv`, `results/snl_ranking_reversal_inf_r35.csv`, `results/snl_ranking_reversal_sens_r35.csv` |
| Table S23 (Tuning change, inner-seed P3, partition optimism & distance bins) | `scripts/run_q1_round2_tabular.py` | `results/table11_tuning_decomposition.csv` |
| Table S24 (Strict per-fold nested F1+/F2+ feature ablations) | `scripts/run_q1_round2_tabular.py`, `scripts/run_strengthen_experiments.py` | `results/f1p_f2p_causal_rankge4_sensitivity.csv` |
| Table S25 (Static conformal & DistNorm/AbstainFar) | `scripts/run_q1_round2_tabular.py` | `results/conformal_v2.csv` |
| Table S26 (17-config hierarchical conformal) | `scripts/r2_exp04_conformal_aci_crosslab.py` | `results/hierarchical_conformal_v2.csv` |
| Table S27 (Sparse/delayed & boundary-conv. ACI) | `scripts/r3_exp02_reconcile.py`, `scripts/exp_r16_aci_and_controls.py` | `results/aci_reconciled_r3.csv`, `results/aci_boundary_sensitivity_r16.csv` |
| Table S28 (Distance refs, Q0 prediction, shifted features & zero-shot/harmonized cross-lab) | `scripts/r2_exp03_stats_batch_and_distance.py`, `scripts/r3_exp02_reconcile.py` | `results/distance_reference_audit.csv`, `results/predict_q0_from_f1.csv`, `results/cross_lab_harmonization_r3.csv` |
| Table S29 (2x2 cross-calibration, 6 non-HUST transfers & 50-draw recovery) | `scripts/r3_exp02_reconcile.py`, `scripts/exp_r32_p1_7_rigor_logo_crosslab.py` | `results/crosslab_2x2_crosscal_r3.csv`, `results/crosslab_nonhust_r32.csv`, `results/crosslab_target_cal_curve_r32.csv` |

### All Figures (11 Figures: 6 Main + 5 Supplementary)
Extended confirmatory and diagnostic figures (`fig02`, `fig03`, `fig05`, `fig07`, `fig09`, `figS05`) are generated by `scripts/generate_r32_main_figures.py` (with `fig01` and `figS01`, `fig04`, `fig06`, `fig08` from `scripts/generate_all_figures.py`) using native TrueType embedding (`pdf.fonttype=42`, zero Type-3 fonts, Times New Roman + STIX `#000000`, Okabe-Ito palette).

| Paper Figure | File | Script | Output CSV(s) |
|---|---|---|---|
| Main Fig. 1 | `fig01.pdf` | `scripts/generate_all_figures.py` (`make_fig01`) | `results/canonical_late40_metrics.csv`, `results/factorial_2x2_effects.csv` |
| Main Fig. 2 | `fig02.pdf` | `scripts/generate_r32_main_figures.py` (`make_fig02_r32`) | `results/canonical_late40_metrics.csv`, `results/snl_fixed_cycle_r32.csv` |
| Main Fig. 3 | `fig03.pdf` | `scripts/generate_r32_main_figures.py` (`make_fig03_r32`) | `results/unified_fixed_budget_factorial_r32.csv`, `results/personalized_target_baselines_r32.csv`, `results/mechanistic_shift_decomp_r32.csv` |
| Main Fig. 4 | `fig05.pdf` | `scripts/generate_r32_main_figures.py` (`make_fig05_r32`) | `results/ranking_reversal_inference_r32.csv`, `results/snl_dose_response_r32.csv`, `results/snl_ranking_reversal_inf_r35.csv`, `results/retrain_bootstrap_all5folds_r32.csv` |
| Main Fig. 5 | `fig07.pdf` | `scripts/generate_r32_main_figures.py` (`make_fig07_r32`) | `results/operational_cost_audit_r36.csv` |
| Main Fig. 6 | `fig09.pdf` | `scripts/generate_r32_main_figures.py` (`make_fig09_r32`) | `results/matr_policy_influence_curve_r32.csv`, `results/cross_lab_harmonization_r3.csv`, `results/crosslab_nonhust_r32.csv`, `results/crosslab_target_cal_curve_r32.csv` |
| Supp. Fig. S1 | `figS01.pdf` | `scripts/generate_all_figures.py` (`make_figS01`) | `results/block_split_all5.csv`, `results/block_size_curve_nasa.csv` |
| Supp. Fig. S2 | `fig04.pdf` | `scripts/generate_all_figures.py` (`make_fig04`) | `results/hybrid_16regimes_matched_sat.csv`, `results/survivorship_common_support_audit.csv` |
| Supp. Fig. S3 | `figS05.pdf` | `scripts/generate_r32_main_figures.py` (`make_figS05_r35`) | `results/budget_curves_snl_r35.csv`, `results/cost_matched_strat_snl_r36.csv` |
| Supp. Fig. S4 | `fig06.pdf` | `scripts/generate_all_figures.py` (`make_fig06`) | `results/canonical_late40_metrics.csv`, `results/stat_batch_corr_sensitivity.csv` |
| Supp. Fig. S5 | `fig08.pdf` | `scripts/generate_all_figures.py` (`make_fig08`) | `results/group_remoteness_p3_variants.csv`, `results/distance_reference_audit.csv` |

## Reproduction Commands
```bash
# Verify archived CSV tables and audit JSON (no public dataset download needed)
python verify_tables.py

# Regenerate extended analyses (requires public datasets staged under data/)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/exp_r17_pnas_insights.py --exp 12346 --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/exp_r17_pnas_insights.py --exp 5 --btr 200 --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/diag_r18_balance_and_abs.py

# Regenerate conformal operator sensitivity, derived checks, and all 11 publication figures
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/diag_r20_checks.py
python scripts/generate_all_figures.py
python scripts/generate_r32_main_figures.py
```

## Dataset Provenance Notes
- **TJU**: Tongji University (Shanghai), 130 commercial NCA, NMC, and blended cells (Zhu et al., 2022).
- **MATR**: Three experimental batches defined by cycling start date (135 unique physical cells after merging five continued Batch-1 cells). Within-dataset MATR F1/F2+ include full-cycle temperature summaries; cross-lab MATR-HUST shared F2 (5) and F2+ (19) exclude MATR F1 and are strictly charging-phase.
- **HUST**: Shared multi-stage fast-charging protocol with 77 distinct multi-stage discharge protocols; grouped evaluation uses ten identifier-prefix groups (1–10).
- **XJTU**: Controlled laboratory cycling including fixed-rate, random-discharge, random-walk, and simulated satellite operating profiles.
- **SNL**: Sandia National Laboratories multi-chemistry archive (61 cells across LFP, NCA, and NMC, 23 condition groups; Preger et al., 2020), evaluated under the locked protocol `data/snl_preregistration.json` (SHA-256 `c77ab36d8e912bb12568939e5c130116fa1a7be1c2f052a0f887a6b07424ac68`).
- **NASA**: Four-cell reference cohort (Saha & Goebel, 2007), reported separately as a small-cohort benchmark.
