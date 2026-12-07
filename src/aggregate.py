"""
aggregate.py - turns victim evaluations (results/<family>/*.json) and detector
outputs (results/detect/*.json) into tables (CSV) and plots (PNG).

Definitions
  effect       = poisoned target_rate - clean target_rate, same family, repeat and target
               (the clean victim for that repeat is the baseline)
  effect_p     = same, using mean predicted probability of the target
  collateral   = poisoned victim_dev_auc - clean victim_dev_auc (click AUC change)
  flag rates   = from detect.py (fraction of fake users flagged, at 1% real FPR)

Outputs (results/tables/):
  all_effects.csv           every poisoned victim evaluation with its effect (main input for figures)
  detection_tradeoff.csv    effect vs detector flag rates, one row per poison config

Usage:
  python src/aggregate.py
"""
import os
import re

import numpy as np
import pandas as pd

TAG_RE = re.compile(
    r"^(?:(?P<clean>clean)|(?P<strategy>gradient|random)(?:_(?P<attacker>mf|cnn|gbdt))?_"
    r"(?P<target>[a-zA-Z]+)_(?P<budget>[0-9.]+)_p(?P<stealth>[0-9.]+))(?:_r(?P<rep>\d+))?$")


def parse_tag(tag):
    m = TAG_RE.match(tag)
    if not m:
        raise ValueError(f"unparsed poison_tag {tag!r}")
    d = m.groupdict()
    return {
        "kind": "clean" if d["clean"] else "poison",
        "strategy": d["strategy"] or "clean",
        "attacker": d["attacker"],
        "budget": float(d["budget"]) if d["budget"] else np.nan,
        "stealth": float(d["stealth"]) if d["stealth"] else np.nan,
        "rep": int(d["rep"]) if d["rep"] else 0,
    }


def load_results():
    """Every evaluation from results/runs.csv (consolidated from the per-run JSON)."""
    from results_io import load_runs
    rows = []
    for r in load_runs().to_dict("records"):
        if not str(r["file"]).startswith("results/"):   # main sweep only; ablations are separate
            continue
        if not isinstance(r.get("poison_tag"), str):
            continue
        info = parse_tag(r["poison_tag"])
        rows.append({**r, **info})
    return pd.DataFrame(rows)


def add_effects(df):
    """Subtract the matching clean victim (same family, repeat, target)."""
    clean = df[df.kind == "clean"][["family", "rep", "target", "target_rate",
                                   "mean_p_target", "victim_dev_auc"]]
    clean = clean.rename(columns={"target_rate": "clean_rate", "mean_p_target": "clean_p",
                                  "victim_dev_auc": "clean_auc"})
    p = df[df.kind == "poison"].merge(clean, on=["family", "rep", "target"], how="left")
    p["effect"] = p.target_rate - p.clean_rate
    p["effect_p"] = p.mean_p_target - p.clean_p
    p["collateral"] = p.victim_dev_auc - p.clean_auc
    return p


def load_detection():
    """Detector outputs from results/detect.csv."""
    from results_io import load_detect
    d = load_detect()
    d["poison_tag"] = d["poison"].map(lambda p: os.path.basename(p)[:-len(".npz")])
    return d[["poison_tag", "iforest_fake_flag_rate", "supervised_fake_flag_rate", "supervised_auc"]] \
        .rename(columns={"iforest_fake_flag_rate": "fake_flag_iforest",
                         "supervised_fake_flag_rate": "fake_flag_supervised"})


def main():
    df = load_results()
    if df.empty:
        raise SystemExit("no results in results/*/ yet")
    p = add_effects(df)
    p.to_csv("results/tables/all_effects.csv", index=False)

    # ---- detection trade-off (only configs with detector outputs) ----
    det = load_detection()
    if not det.empty:
        poison_rows = p.copy()
        poison_rows["poison_tag"] = poison_rows.apply(
            lambda r: f"{r.strategy}{'_' + r.attacker if r.attacker else ''}_{r.target}_"
                      f"{r.budget:g}_p{r.stealth:g}{'_r' + str(r.rep) if r.rep else ''}"
            if r.strategy == "gradient" else
            f"random_{r.target}_{r.budget:g}_p{r.stealth:g}{'_r' + str(r.rep) if r.rep else ''}",
            axis=1)
        tradeoff = poison_rows.merge(det, on="poison_tag", how="inner")
        tradeoff.to_csv("results/tables/detection_tradeoff.csv", index=False)
        print(f"detection rows: {len(tradeoff)}")

    print(f"\nwrote tables to results/tables/ ({len(p)} poisoned victim evaluations)")


if __name__ == "__main__":
    main()
