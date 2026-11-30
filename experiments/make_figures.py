"""
make_figures.py - figures for the write-up and presentation.

Outputs (results/analysis/figures/):
  fig1_budget_curves.png     effect vs budget, gradient vs random, per family (95% CI)
  fig2_paired_targets.png    gradient minus random per target at 1% (paired)
  fig3_displacement.png      change in mean interest probability per category (top changes)
  fig4_ranking.png           click ranking of target articles, clean vs poisoned
  fig5_pool_overlap.png      share of real dev histories containing a pool article
  fig6_detection.png         effect vs supervised detector flag rate (sweep, all configs)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results/analysis/figures"
os.makedirs(OUT, exist_ok=True)
COL = {"cnn": "#1f77b4", "mf": "#ff7f0e", "gbdt": "#2ca02c"}
LAB = {"cnn": "CNN", "mf": "MF", "gbdt": "GBDT"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def fig1():
    c = pd.read_csv("results/analysis/budget_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, fam in zip(axes, ["cnn", "mf", "gbdt"]):
        for strat, style, mark in [("gradient", "-", "o"), ("random", "--", "s")]:
            g = c[(c.family == fam) & (c.strategy == strat)].sort_values("budget")
            x = g.budget * 100
            ax.plot(x, g.effect_mean * 100, style, marker=mark, color=COL[fam],
                    alpha=1.0 if strat == "gradient" else 0.6, label=strat)
            ax.fill_between(x, g.ci_low * 100, g.ci_high * 100, color=COL[fam],
                            alpha=0.12 if strat == "gradient" else 0.06)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(LAB[fam])
        ax.set_xlabel("poison budget (% of train users)")
        ax.set_xticks([0.25, 0.5, 1, 2])
    axes[0].set_ylabel("effect on target rate (points)")
    axes[0].legend(frameon=False)
    fig.suptitle("Attack effect grows with budget; gradient and random are close (sports-heavy 5-target set, p5)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_budget_curves.png", dpi=160)
    plt.close(fig)


def fig2():
    """One row per family. Each dot is one target (1%, p5, repeat 0): gradient minus random.
    Vertical position only separates the families (jitter is for readability, not data)."""
    p = pd.read_csv("results/tables/all_effects.csv")
    p = p[(p.kind == "poison") & (p.budget == 0.01) & (p.stealth == 5) & (p.rep == 0)]
    pv = p.pivot_table(index=["family", "target"], columns="strategy", values="effect").dropna().reset_index()
    pv["diff"] = pv["gradient"] - pv["random"]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for row, fam in enumerate(["cnn", "mf", "gbdt"]):
        g = pv[pv.family == fam]
        y = row + rng.uniform(-0.18, 0.18, size=len(g))
        ax.scatter(g["diff"] * 100, y, color=COL[fam], s=26, alpha=0.8, zorder=3)
        ax.scatter([g["diff"].mean() * 100], [row], marker="D", s=60, color="black", zorder=4)
        ax.text(-2.6, row, LAB[fam], va="center", ha="right",
                color=COL[fam], fontweight="bold")
    ax.axvline(0, color="grey", lw=0.8, zorder=1)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["", "", ""])
    ax.set_ylim(2.6, -0.6)
    ax.set_xlabel("gradient minus random, effect in points (one dot per target; black diamond = mean)")
    ax.set_title("No consistent advantage for gradient guidance (1%, p5, 14 targets)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_paired_targets.png", dpi=160)
    plt.close(fig)


def fig3():
    d = pd.read_csv("results/analysis/displacement.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
    for ax, fam in zip(axes, ["cnn", "mf", "gbdt"]):
        g = d[d.family == fam].copy()
        g = g.reindex(g.change.abs().sort_values(ascending=False).index).head(8)
        g = g.sort_values("change")
        colors = ["#d62728" if v < 0 else "#2ca02c" for v in g.change]
        ax.barh(g.category, g.change * 100, color=colors)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(LAB[fam])
        ax.set_xlabel("change in mean probability (points)")
    fig.suptitle("Where the target's gain comes from: largest category changes (sports, 2%, proxy)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_displacement.png", dpi=160)
    plt.close(fig)


def fig4():
    r = pd.read_csv("results/analysis/ranking.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    w = 0.35
    x = np.arange(3)
    fams = ["cnn", "mf", "gbdt"]
    for j, variant in enumerate(["clean", "proxy"]):
        g = r[r.variant == variant].set_index("family").loc[fams]
        axes[0].bar(x + (j - 0.5) * w, g.mean_percentile_target_candidates, w,
                    label=variant, color=["#9ecae1", "#3182bd"][j])
        axes[1].bar(x + (j - 0.5) * w, g.top1_target_rate * 100, w,
                    label=variant, color=["#9ecae1", "#3182bd"][j])
    for ax, title, yl in [(axes[0], "Mean percentile rank of target articles", "percentile (lower = higher)"),
                          (axes[1], "Top-scored article is a target", "% of impressions")]:
        ax.set_xticks(x)
        ax.set_xticklabels([LAB[f] for f in fams])
        ax.set_title(title)
        ax.set_ylabel(yl)
    axes[0].legend(frameon=False)
    fig.suptitle("Click ranking on dev impressions, clean vs poisoned (sports, 2%, proxy)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_ranking.png", dpi=160)
    plt.close(fig)


def fig5():
    labels = ["MF proxy", "MF loss-aligned", "CNN proxy", "CNN loss-aligned"]
    vals = [0.0014, 7.5104, 0.7942, 7.4707]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = ["#9ecae1", "#3182bd", "#9ecae1", "#3182bd"]
    ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 9)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, f"{v:.2f}%" if v >= 0.1 else f"{v:.4f}%", ha="center")
    ax.set_ylabel("% of real dev users with ≥1 pool article")
    ax.set_title("Pool coverage: the loss-aligned pool reaches real users")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_pool_overlap.png", dpi=160)
    plt.close(fig)


def fig6():
    d = pd.read_csv("results/tables/detection_tradeoff.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for (fam, strat), g in d.groupby(["family", "strategy"]):
        ax.scatter(g.fake_flag_supervised * 100, g.effect * 100, s=12, alpha=0.5,
                   color=COL[fam], marker="o" if strat == "gradient" else "^",
                   label=f"{LAB[fam]} {strat}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("fakes flagged by supervised detector (%, at 1% real FPR)")
    ax.set_ylabel("effect on target rate (points)")
    ax.set_title("Attack effect vs detectability (all sweep configurations)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_detection.png", dpi=160)
    plt.close(fig)


def fig_coverage_effect():
    """Coverage rose ~10x for the loss-aligned pool; the five-seed CNN effect did not follow."""
    seeds = pd.read_csv("results/analysis/seed_effects_sports.csv").set_index("arm")
    arms = ["proxy", "loss-aligned"]
    coverage = {"proxy": 0.79, "loss-aligned": 7.47}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    colors = ["#9ecae1", "#3182bd"]
    ax1.bar(arms, [coverage[a] for a in arms], color=colors)
    for i, a in enumerate(arms):
        ax1.text(i, coverage[a] + 0.2, f"{coverage[a]:.2f}%", ha="center")
    ax1.set_ylim(0, 9)
    ax1.set_ylabel("% of real dev users with >=1 pool article")
    ax1.set_title("Coverage of real users (CNN, sports, 2%)")
    means = [seeds.loc[a, "mean_effect"] * 100 for a in arms]
    sds = [seeds.loc[a, "sd_effect"] * 100 for a in arms]
    ax2.bar(arms, means, yerr=sds, capsize=6, color=colors)
    for i, a in enumerate(arms):
        ax2.text(i + 0.1, means[i] + sds[i] + 0.3, f"{means[i]:+.1f}", ha="left", fontsize=9)
    ax2.axhline(0, color="grey", lw=0.8)
    ax2.set_ylim(-4, 5)
    ax2.set_ylabel("effect on sports target rate (points)")
    ax2.set_title("Effect, mean of 5 seeds (bars: +/-1 SD)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_coverage_effect.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig_coverage_effect()
    print("wrote figures to", OUT, sorted(os.listdir(OUT)))
