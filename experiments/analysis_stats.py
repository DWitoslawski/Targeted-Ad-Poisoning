"""
analysis_stats.py - analyses 3 and 4 from results/tables/all_effects.csv.

  3. Budget curves: mean effect per family/strategy/budget at p5, with a 95% t-interval
     over every run (targets x repeats where available).
  4. Paired gradient-vs-random test per family at 1%, p5, repeat 0, across the 14
     targets: mean difference, 95% bootstrap CI, Wilcoxon signed-rank p, and sign test.

Outputs: results/analysis/budget_curves.csv, results/analysis/paired_test.csv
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

# ---- 4. paired gradient vs random at 1%, p5, repeat 0 ----
base = df[(df.budget == 0.01) & (df.stealth == 5) & (df.rep == 0)]
pv = base.pivot_table(index=["family", "target"], columns="strategy", values="effect").dropna()
rng = np.random.default_rng(0)
out = []
for fam, g in pv.groupby(level=0):
    d = (g["gradient"] - g["random"]).values
    n = len(d)
    boots = np.array([rng.choice(d, n, replace=True).mean() for _ in range(5000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    w = stats.wilcoxon(d) if np.any(d != 0) else None
    pos = int((d > 0).sum()); neg = int((d < 0).sum())
    sign_p = stats.binomtest(pos, pos + neg, 0.5).pvalue if (pos + neg) > 0 else np.nan
    out.append({"family": fam, "n_targets": n, "mean_gradient_minus_random": round(d.mean(), 5),
                "bootstrap_ci_low": round(lo, 5), "bootstrap_ci_high": round(hi, 5),
                "wilcoxon_p": round(float(w.pvalue), 4) if w else np.nan,
                "sign_test_p": round(float(sign_p), 4), "gradient_wins": pos, "random_wins": neg})
paired = pd.DataFrame(out)
paired.to_csv(f"{RES}/paired_test.csv", index=False)
print("\npaired gradient - random at 1%, p5, 14 targets:")
print(paired.to_string(index=False))
