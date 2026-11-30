"""
results_io.py - read access to the consolidated results, so analysis scripts run from a clone
without the raw per-run JSON (which is git-ignored).

  load_runs()     one row per evaluation (results/runs.csv)
  rate_of(path)   target rate for a result file path, or None if that run is not logged
  load_detect()   one row per detector run (results/detect.csv)
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "runs.csv")
DETECT = os.path.join(ROOT, "results", "detect.csv")


def load_runs():
    return pd.read_csv(RUNS)


def rate_of(path):
    """path as written by consolidate_results.py, e.g. 'results/cnn/clean__sports.json'."""
    df = load_runs()
    hit = df.loc[df["file"] == path, "target_rate"]
    return float(hit.iloc[0]) if len(hit) else None


def load_detect():
    return pd.read_csv(DETECT)
