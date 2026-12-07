"""
analysis_seeds.py - saves the seed-matched effect tables used in the write-up.

Effect = poisoned victim target rate minus the clean victim with the SAME victim seed.
Outputs (results/analysis/):
  seed_effects_sports.csv   per arm, per seed (1-5) effect on sports (CNN, 2%, p5), with mean and SD
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import os
import statistics as st

import pandas as pd

RES = "results/analysis"
os.makedirs(RES, exist_ok=True)


from results_io import rate_of


def rate(path):
    return rate_of(path)


CLEAN_SPORTS = {1: "results/cnn/clean__sports.json", 2: "results/cnn/clean_r1__sports.json",
                3: "results/cnn/clean_r2__sports.json", 4: "results_ablation/clean_vs4__sports.json",
                5: "results_ablation/clean_vs5__sports.json"}
SPORTS = {
    "proxy": {1: "results/cnn/gradient_cnn_sports_0.02_p5__sports.json",
              2: "results/cnn/gradient_cnn_sports_0.02_p5_r1__sports.json",
              3: "results/cnn/gradient_cnn_sports_0.02_p5_r2__sports.json",
              4: "results_ablation/gradient_cnn_sports_0.02_p5_vs4__sports.json",
              5: "results_ablation/gradient_cnn_sports_0.02_p5_vs5__sports.json"},
    "random": {1: "results/cnn/random_sports_0.02_p5__sports.json",
               2: "results/cnn/random_sports_0.02_p5_r1__sports.json",
               3: "results/cnn/random_sports_0.02_p5_r2__sports.json",
               4: "results_ablation/random_sports_0.02_p5_vs4__sports.json",
               5: "results_ablation/random_sports_0.02_p5_vs5__sports.json"},
    "loss-aligned": {1: "results_ablation/losspool_cnn_sports_0.02_p5__sports.json",
                     2: "results_ablation/losspool_cnn_sports_0.02_p5_vs2__sports.json",
                     3: "results_ablation/losspool_cnn_sports_0.02_p5_vs3__sports.json",
                     4: "results_ablation/losspool_cnn_sports_0.02_p5_vs4__sports.json",
                     5: "results_ablation/losspool_cnn_sports_0.02_p5_vs5__sports.json"},
    "bilevel": {s: f"results_ablation/bilevel_cnn_sports_0.02_p5{'' if s == 1 else f'_vs{s}'}__sports.json"
                for s in range(1, 6)},
    "dose 5 pos": {s: f"results_ablation/ctrl_cnn_sports_0.02_p5_pos5_vs{s}__sports.json" for s in range(1, 6)},
    "dose 10 pos": {s: f"results_ablation/ctrl_cnn_sports_0.02_p5_pos10_vs{s}__sports.json" for s in range(1, 6)},
    "dose 20 pos": {s: f"results_ablation/ctrl_cnn_sports_0.02_p5_pos20_vs{s}__sports.json" for s in range(1, 6)},
}

rows = []
for arm, files in SPORTS.items():
    effs = {}
    for s in range(1, 6):
        r, c = rate(files[s]), rate(CLEAN_SPORTS[s])
        if r is not None and c is not None:
            effs[s] = r - c
    vals = list(effs.values())
    row = {"arm": arm, "n_seeds": len(vals),
           "mean_effect": round(st.mean(vals), 4) if vals else None,
           "sd_effect": round(st.stdev(vals), 4) if len(vals) > 1 else None}
    for s in range(1, 6):
        row[f"seed{s}"] = round(effs[s], 4) if s in effs else None
    rows.append(row)
seeds = pd.DataFrame(rows)
seeds.to_csv(f"{RES}/seed_effects_sports.csv", index=False)
print(seeds.to_string(index=False))
