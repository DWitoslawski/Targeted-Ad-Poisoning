"""
consolidate_results.py - merges every per-run evaluation JSON (results/<family>/*.json and
results_ablation/*.json) into one table, results/runs.csv, so the repo tracks one file instead
of ~1,000. The raw JSON files stay on disk and are git-ignored.

Columns: file, family, poison_tag, target, target_rate, mean_p_target, victim_dev_auc, n_dev_users.
"""
import glob
import json
import os

import pandas as pd

ROOTS = ["results", "results_ablation"]
rows = []
for root in ROOTS:
    for path in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        if os.path.join("results", "detect") in path or os.path.join("results", "analysis") in path \
                or os.path.join("results", "tables") in path:
            continue
        try:
            r = json.load(open(path))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(r, dict) or "target_rate" not in r:
            continue
        rows.append({"file": path, "family": r.get("family"), "poison_tag": r.get("poison_tag"),
                     "target": r.get("target"), "target_rate": r.get("target_rate"),
                     "mean_p_target": r.get("mean_p_target"), "victim_dev_auc": r.get("victim_dev_auc"),
                     "n_dev_users": r.get("n_dev_users")})
df = pd.DataFrame(rows).sort_values("file")
os.makedirs("results", exist_ok=True)
df.to_csv("results/runs.csv", index=False)
print(f"wrote results/runs.csv with {len(df)} runs")

# ---- detector outputs (results/detect/*.json) -> results/detect.csv ----
det = []
for path in sorted(glob.glob(os.path.join("results", "detect", "*.json"))):
    d = json.load(open(path))
    det.append({k: d[k] for k in d if not isinstance(d[k], dict)})
pd.DataFrame(det).to_csv("results/detect.csv", index=False)
print(f"wrote results/detect.csv with {len(det)} detector runs")
