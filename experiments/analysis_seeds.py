"""
analysis_seeds.py - saves the seed-matched effect tables used in the write-up.

Effect = poisoned victim target rate minus the clean victim with the SAME victim seed.
Outputs (results/analysis/):
  seed_effects_sports.csv   per arm, per seed (1-5) effect on sports (CNN, 2%, p5), with mean and SD
  fixed_epoch.csv           10-epoch final-model check (sports), clean vs proxy, seeds 1-3
  weather.csv               weather (CNN, 2%, p5), loss-aligned vs proxy vs random, seeds 1-3
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import json
import os
import statistics as st

import pandas as pd

RES = "results/analysis"
os.makedirs(RES, exist_ok=True)


def rate(path):
    return json.load(open(path))["target_rate"] if os.path.exists(path) else None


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

# ---- fixed-epoch check ----
fc = [rate(f"results_ablation/fixed_clean_sports_vs{s}__sports.json") for s in [1, 2, 3]]
fp = [rate(f"results_ablation/fixed_gradient_cnn_sports_0.02_p5_sports_vs{s}__sports.json") for s in [1, 2, 3]]
fixed = pd.DataFrame({"seed": [1, 2, 3], "clean_rate": fc, "proxy_rate": fp,
                      "proxy_effect": [round(p - c, 4) for p, c in zip(fp, fc)]})
fixed.to_csv(f"{RES}/fixed_epoch.csv", index=False)
print("\nfixed-epoch (10 epochs, final model):")
print(fixed.to_string(index=False))

# ---- weather ----
wc = {s: rate(f"results/cnn/clean{'' if s == 1 else f'_r{s - 1}'}__weather.json") for s in [1, 2, 3]}
wfiles = {
    "loss-aligned": {s: f"results_ablation/es_losspool_cnn_weather_0.02_p5_weather_vs{s}__weather.json" for s in [1, 2, 3]},
    "proxy": {s: f"results/cnn/gradient_cnn_weather_0.02_p5{'' if s == 1 else f'_r{s - 1}'}__weather.json" for s in [1, 2, 3]},
    "random": {s: f"results/cnn/random_weather_0.02_p5{'' if s == 1 else f'_r{s - 1}'}__weather.json" for s in [1, 2, 3]},
}
wrows = []
for arm, files in wfiles.items():
    e = {s: rate(files[s]) - wc[s] for s in [1, 2, 3] if rate(files[s]) is not None and wc[s] is not None}
    vals = list(e.values())
    wrows.append({"arm": arm, "n_seeds": len(vals), "mean_effect": round(st.mean(vals), 4),
                  "sd_effect": round(st.stdev(vals), 4) if len(vals) > 1 else None})
weather = pd.DataFrame(wrows)
weather.to_csv(f"{RES}/weather.csv", index=False)
print("\nweather (CNN, 2%, p5):")
print(weather.to_string(index=False))
