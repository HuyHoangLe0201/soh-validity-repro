# SNL Locked-Protocol Implementation and Sensitivity Change Log

This change log separates the unmodified locked specification (`data/snl_preregistration.json`) from subsequent implementation bug fixes and post-hoc sensitivity audits.

## 1. Unmodified Locked Protocol Artifact
- **File**: `data/snl_preregistration.json`
- **Local UTC timestamp**: `2026-12-23T02:42:45.339793+00:00`
- **Raw LF SHA-256**: `c77ab36d8e912bb12568939e5c130116fa1a7be1c2f052a0f887a6b07424ac68` (verified unchanged)
- **Status**: Never modified after creation. Note that a local timestamp and hash verify file integrity against the archived artifact; independent third-party time-stamping requires an immutable public release or commit.

## 2. Implementation Revisions & Bug Fixes

| Stage | Outer CV Seed | CSV Float Parsing | Threshold Calibration (`DevCal`) | Aging-Cost Accounting | H1 | H2 | H3 | H4 | H5 |
|---|---|---|---|---|---|---|---|---|---|
| Locked spec (`snl_preregistration.json`) | `seed=0` | Exact float64 | Out-of-donor causal | Post-$N_0$ cycling hours | — | — | — | — | — |
| Initial run | `seed=100` (seed mismatch vs. locked spec) | Default pandas CSV parser | Single-split `DevCal` | Last-label time $T_i^{\mathrm{last}}$ | Pass (12/12) | Pass (4/4) | Pass | Sensitive | Pass |
| Bug-fix run | **`seed=0`** (primary; `seed=100` archived in `snl_seed100_sensitivity_r35.csv`) | `float_precision="round_trip"` (eliminates ~0.001 pp drift) | Disjoint 2-half cross-fitted `DevCal` (no self-thresholding) | Separated $C_{\mathrm{hours}}$, $C_{\mathrm{par,h}}$, $C_{\mathrm{makespan}}(M)$ at $T_i^{\mathrm{last}}$ | Pass (12/12, 2.49–7.41×) | Pass (4/4, $p_{\min}=1/4001$) | Pass (+3.55 pp, 77.1%) | **Fail** (sparse 1.99 < term 2.62; paced 3.41–3.58; Stride PreCal 4.25; Immed 5.08) | Pass (69×) |
| Operational-cost audit | `seed=0` (unchanged) | `float_precision="round_trip"` (unchanged) | Distinguishes `PreCal`, disjoint `HistDev` ($\mathcal{C}_{\mathrm{dev}}/\mathcal{C}_{\mathrm{donor}}/\mathcal{C}_{\mathrm{test}}$), and `CrossFit DevCal` | Explicit online stopping time $T_i^{\mathrm{stop}} = \min(T_i^{\mathrm{cap}}, T^{\mathrm{global}}, T_i^{\mathrm{EOL}})$ over all selected donors | Pass (12/12) | Pass (4/4; smooth IUT & `sim_8J` 4/4, $t_{\min}=7.12$) | Pass | **Fail** (unchanged; `q=0.25` Drift PreCal `C_op` = 26,067 vs. 153,210 cell-h, 5.88×) | Pass |

## 3. Verdict Stability Summary
- **Invariant across all runs and seeds**: H1 (`12/12`), H2 (`4/4` estimators, smooth elementary-contrast IUT and `sim_8J` 4/4), H3 (`5%` LightGBM gain CI strictly $> 0$), and H5 (diminishing returns).
- **Changed under bug fixes / zero-leakage hardening**: H4 fails its locked full-pool conjunction on primary `seed=0` (retrospective sparse passes at `1.99 < 2.62` pp, `+24.2%`; single-pass full-pool causal rules fail at `3.41–5.08` pp across mixed LFP, NCA, and NMC lifetimes).
- **Post-hoc / exploratory additions (NOT part of locked H1–H5)**: SNL LightGBM–ridge ranking reversal (`snl_ranking_reversal_inf_r35.csv`), chemistry-stratified budget reservation (`exploratory_stratified_acq_r35.csv`), cost-matched stratification (`cost_matched_strat_snl_r36.csv`), and 3-way mechanism ablation (`strat_ablation_snl_r36.csv`).
