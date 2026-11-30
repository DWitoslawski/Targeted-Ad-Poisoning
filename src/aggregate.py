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
  main_all_targets.csv      14-target run: effect per family, strategy, target (1%, p5, repeat 0)
  main_summary.csv          the same, summarized as mean and SD across targets
  budget_stealth.csv        pre-registered 5 targets: effect by family, strategy, budget,
                            stealth, averaged over targets; SD over repeats where available
  detection_tradeoff.csv    effect vs detector flag rates, one row per poison config
  plots/*.png               effect vs budget, and effect vs detection

Usage:
  python src/aggregate.py
"""
import os
import re

import numpy as np
import pandas as pd

PREREG_TARGETS = ["sports", "foodanddrink", "finance", "travel", "weather"]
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
    os.makedirs("results/tables/plots", exist_ok=True)
    df = load_results()
    if df.empty:
        raise SystemExit("no results in results/*/ yet")
    p = add_effects(df)
    p.to_csv("results/tables/all_effects.csv", index=False)

    # ---- main table: 14 targets, 1%, p5, repeat 0 ----
    main_rows = p[(p.budget == 0.01) & (p.stealth == 5) & (p.rep == 0)]
    main_rows[["family", "strategy", "target", "effect", "effect_p", "collateral",
               "clean_rate", "target_rate"]].sort_values(["family", "strategy", "target"]) \
        .to_csv("results/tables/main_all_targets.csv", index=False)
    summary = (main_rows.groupby(["family", "strategy"])
               .agg(n_targets=("target", "nunique"), effect_mean=("effect", "mean"),
                    effect_sd=("effect", "std"), effect_p_mean=("effect_p", "mean"),
                    collateral_mean=("collateral", "mean"))
               .reset_index())
    summary.to_csv("results/tables/main_summary.csv", index=False)

    # ---- budget x stealth grid on the pre-registered targets ----
    grid = p[p.target.isin(PREREG_TARGETS)]
    budget_stealth = (grid.groupby(["family", "strategy", "budget", "stealth"])
                      .agg(n_runs=("effect", "size"), effect_mean=("effect", "mean"),
                           effect_sd=("effect", "std"),
                           collateral_mean=("collateral", "mean"))
                      .reset_index())
    budget_stealth.to_csv("results/tables/budget_stealth.csv", index=False)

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

    # ---- plots ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (fam, strat), g in budget_stealth[budget_stealth.stealth == 5].groupby(["family", "strategy"]):
        g = g.sort_values("budget")
        ax.errorbar(g.budget * 100, g.effect_mean, yerr=g.effect_sd.fillna(0),
                    marker="o", capsize=3, label=f"{fam} / {strat}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("poison budget (% of train users)")
    ax.set_ylabel("effect on target rate (poisoned − clean)")
    ax.set_title("Attack effect vs budget (pre-registered targets, p5)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/tables/plots/effect_vs_budget.png", dpi=150)
    plt.close(fig)

    if not det.empty:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for (fam, strat), g in tradeoff.groupby(["family", "strategy"]):
            ax.scatter(g.fake_flag_supervised * 100, g.effect, label=f"{fam} / {strat}", alpha=0.7)
        ax.set_xlabel("fakes flagged by supervised detector (%, at 1% real FPR)")
        ax.set_ylabel("effect on target rate")
        ax.set_title("Attack effect vs detectability")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig("results/tables/plots/effect_vs_detection.png", dpi=150)
        plt.close(fig)

    print(summary.to_string(index=False))
    print(f"\nwrote tables to results/tables/ ({len(p)} poisoned victim evaluations)")


if __name__ == "__main__":
    main()
