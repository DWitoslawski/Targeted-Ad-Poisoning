"""
analysis_stats.py - budget curves from results/tables/all_effects.csv.

Mean effect per family/strategy/budget at p5, with a 95% t-interval over every run
(targets x repeats where available).

Outputs: results/analysis/budget_curves.csv
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd
from scipy import stats

RES = "results/analysis"
df = pd.read_csv("results/tables/all_effects.csv")
df = df[df.kind == "poison"]

# ---- 3. budget curves ----
p5 = df[df.stealth == 5]
rows = []
for (fam, strat, b), g in p5.groupby(["family", "strategy", "budget"]):
    x = g.effect.dropna().values
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    rows.append({"family": fam, "strategy": strat, "budget": b, "n": n,
                 "effect_mean": round(m, 5), "ci_low": round(m - tcrit * se, 5),
                 "ci_high": round(m + tcrit * se, 5)})
curves = pd.DataFrame(rows).sort_values(["family", "strategy", "budget"])
curves.to_csv(f"{RES}/budget_curves.csv", index=False)
print("budget curves (p5, mean and 95% CI):")
print(curves.to_string(index=False))
