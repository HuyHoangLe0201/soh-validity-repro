"""Revision 11: Compute exact Balanced RMSE alongside Pooled and Macro RMSE
for the canonical MATR 70-policy leave-one-group-out comparison across 3 regimes.
"""
from __future__ import annotations
import os

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev_r11"
# OUT created lazily inside main() when writing outputs
REF_CSV = SC / "new_results" / "major_rev_r2" / "matr_3regime_ranking_summary.csv"

sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import build_f1p


def main() -> None:
    dm_raw, mf1 = load_ds("matr")
    dm, mf1p = build_f1p(dm_raw, mf1)
    ym = dm["SOH_rated"].values.astype(float)
    pol = dm["policy"].values
    upol = sorted(dm["policy"].unique())
    X1 = dm[mf1].values.astype(float)
    X1p = dm[mf1p].values.astype(float)
    late_m = late_mask(dm)

    ref = pd.read_csv(REF_CSV).set_index("evaluation_domain")
    rows = []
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

        ye = ym[mask_eval]
        plr = pr_r[mask_eval]
        pll = pr_l[mask_eval]
        pe = pol[mask_eval]
        dfp = pd.DataFrame({"p": pe, "se_l": (pll - ye) ** 2, "se_r": (plr - ye) ** 2})
        mse_u = dfp.groupby("p")[["se_l", "se_r"]].mean()
        rmse_u = mse_u.pow(0.5)

        pool_l = float(np.sqrt(dfp["se_l"].mean()))
        pool_r = float(np.sqrt(dfp["se_r"].mean()))
        bal_l = float(np.sqrt(mse_u["se_l"].mean()))
        bal_r = float(np.sqrt(mse_u["se_r"].mean()))
        mac_l = float(rmse_u["se_l"].mean())
        mac_r = float(rmse_u["se_r"].mean())
        wins = int((rmse_u["se_l"] < rmse_u["se_r"]).sum())

        rref = ref.loc[label]
        assert abs(round(pool_l, 3) - rref["pooled_lgbm"]) <= 0.001, (label, pool_l, rref["pooled_lgbm"])
        assert abs(round(pool_r, 3) - rref["pooled_ridge"]) <= 0.001, (label, pool_r, rref["pooled_ridge"])
        assert abs(round(mac_l, 3) - rref["macro_lgbm"]) <= 0.001, (label, mac_l, rref["macro_lgbm"])
        assert abs(round(mac_r, 3) - rref["macro_ridge"]) <= 0.001, (label, mac_r, rref["macro_ridge"])

        rows.append({
            "evaluation_domain": label,
            "n_policies": int(len(mse_u)),
            "n_rows": int(len(dfp)),
            "pooled_lgbm": round(pool_l, 4),
            "pooled_ridge": round(pool_r, 4),
            "pooled_winner": "LightGBM" if pool_l < pool_r else "Ridge",
            "balanced_lgbm": round(bal_l, 4),
            "balanced_ridge": round(bal_r, 4),
            "balanced_winner": "LightGBM" if bal_l < bal_r else "Ridge",
            "macro_lgbm": round(mac_l, 4),
            "macro_ridge": round(mac_r, 4),
            "macro_winner": "LightGBM" if mac_l < mac_r else "Ridge",
            "lgbm_policy_wins": f"{wins}/70",
        })

    out_df = pd.DataFrame(rows)
    out_csv = OUT / "matr_3regime_balanced_rmse.csv"
    out_df.to_csv(out_csv, index=False)
    print(out_df.to_string(index=False))
    print(f"SAVED & ASSERTED OK -> {out_csv}")


if __name__ == "__main__":
    main()
