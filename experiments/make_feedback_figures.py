"""
make_feedback_figures.py - figures requested in PRESENTATION_FEEDBACK.md, built from REAL data.

  fig_seed_strip.png        per-seed effects for each arm (sports, CNN, 2%, p5), with the
                            clean-victim target-rate SD across seeds as a shaded band
  fig_clean_noise.png       clean-victim target rates on sports, all logged seeds per family
  fig_target_box.png        effect across all 14 targets (1%, p5, repeat 0), by family and strategy
  fig_collateral.png        collateral AUC change vs effect, one point per sweep run
  fig_stealth_scores.png    real vs fake Isolation Forest scores (CNN proxy poison, sports, 2%, p5)

Outputs: results/analysis/figures/
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results/analysis/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {"cnn": "#1f77b4", "mf": "#ff7f0e", "gbdt": "#2ca02c"}
LAB = {"cnn": "CNN", "mf": "MF", "gbdt": "GBDT"}


def rate(path):
    return json.load(open(path))["target_rate"] if os.path.exists(path) else None


# ---------- clean-victim target rates on sports, all logged seeds ----------
CLEAN = {
    "cnn": [rate("results/cnn/clean__sports.json"), rate("results/cnn/clean_r1__sports.json"),
            rate("results/cnn/clean_r2__sports.json"), rate("results_ablation/clean_vs4__sports.json"),
            rate("results_ablation/clean_vs5__sports.json")],
    "gbdt": [rate("results/gbdt/clean__sports.json"), rate("results/gbdt/clean_r1__sports.json"),
             rate("results/gbdt/clean_r2__sports.json")],
    "mf": [rate("results/mf/clean__sports.json")],
}
CLEAN = {k: [v for v in vals if v is not None] for k, vals in CLEAN.items()}


def fig_clean_noise():
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, fam in enumerate(["cnn", "gbdt", "mf"]):
        vals = np.array(CLEAN[fam]) * 100
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)) * (len(vals) > 1),
                   vals, s=60, color=COL[fam], zorder=3)
        label = (f"n={len(vals)}, SD {np.std(vals, ddof=1):.1f} pts" if len(vals) > 1
                 else f"n=1 (no spread estimate)")
        ax.text(i, vals.max() + 0.6, label, ha="center", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{LAB[f]} (clean)" for f in ["cnn", "gbdt", "mf"]])
    ax.set_ylabel("target rate on sports (%)")
    ax.set_title("Clean-victim noise floor: the same config, different seeds")
    ax.set_ylim(min(min(v) for v in CLEAN.values()) * 100 - 2, max(max(v) for v in CLEAN.values()) * 100 + 3)
    fig.text(0.01, 0.01, "MF has one logged clean seed; GBDT and CNN have 3 and 5 seeds.", fontsize=8, color="grey")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_clean_noise.png", dpi=160)
    plt.close(fig)


# ---------- per-seed strip for the five-seed comparison ----------
def fig_seed_strip():
    df = pd.read_csv("results/analysis/seed_effects_sports.csv")
    arms = df["arm"].tolist()
    clean_sd = np.std([v for v in CLEAN["cnn"]], ddof=1) * 100
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axvspan(-clean_sd, clean_sd, color="grey", alpha=0.15, zorder=0)
    for i, arm in enumerate(arms):
        row = df[df.arm == arm].iloc[0]
        pts = [row[f"seed{s}"] for s in range(1, 6) if pd.notna(row[f"seed{s}"])]
        y = np.full(len(pts), i)
        ax.scatter(np.array(pts) * 100, y, s=45, color="#444444", alpha=0.8, zorder=3)
        ax.scatter([row["mean_effect"] * 100], [i], marker="D", s=70, color="#d62728", zorder=4)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms)
    ax.invert_yaxis()
    ax.set_xlabel("effect on sports target rate (points), one dot per seed; red = mean")
    ax.set_title("Five matched seeds per arm: effects overlap heavily across methods")
    fig.text(0.01, 0.01, f"Shaded: ±1 SD of clean-victim target rates across seeds ({clean_sd:.1f} pts). "
             "Dots are individual seeds; red diamonds are arm means.", fontsize=8, color="grey")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/fig_seed_strip.png", dpi=160)
    plt.close(fig)


# ---------- effect across 14 targets ----------
def fig_target_box():
    d = pd.read_csv("results/tables/all_effects.csv")
    d = d[(d.kind == "poison") & (d.budget == 0.01) & (d.stealth == 5) & (d.rep == 0)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    groups, labels, colors = [], [], []
    for fam in ["cnn", "mf", "gbdt"]:
        for strat in ["gradient", "random"]:
            g = d[(d.family == fam) & (d.strategy == strat)].effect.dropna().values * 100
            groups.append(g)
            labels.append(f"{LAB[fam]}\n{strat}")
            colors.append(COL[fam])
    bp = ax.boxplot(groups, patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    for i, g in enumerate(groups, start=1):
        ax.scatter(np.full(len(g), i) + np.linspace(-0.12, 0.12, len(g)), g, s=12, color="black", zorder=3)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("effect on target rate (points)")
    ax.set_title("Effect across all 14 targets (1%, p5)")
    ax.annotate("news: majority class (71% clean\nbaseline), argmax metric saturates",
                xy=(1, np.min(groups[0])), xytext=(2.6, -3.2), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="grey"))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_target_box.png", dpi=160)
    plt.close(fig)


# ---------- collateral vs effect ----------
def fig_collateral():
    d = pd.read_csv("results/tables/all_effects.csv")
    d = d[d.kind == "poison"].dropna(subset=["effect", "collateral"])
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for fam in ["cnn", "mf", "gbdt"]:
        g = d[d.family == fam]
        ax.scatter(g.collateral * 100, g.effect * 100, s=10, alpha=0.45, color=COL[fam], label=LAB[fam])
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("click-AUC change vs matched clean victim (points x100)")
    ax.set_ylabel("effect on target rate (points)")
    ax.set_title("Collateral cost vs effect, every sweep run")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_collateral.png", dpi=160)
    plt.close(fig)


# ---------- stealth score distributions ----------
def fig_stealth_scores():
    sys.path.insert(0, ".")
    import detect
    from sklearn.ensemble import IsolationForest
    cat2idx = json.load(open("data/processed/category_vocab.json"))
    t = cat2idx["sports"]
    C = len(cat2idx)
    cat = np.load("data/processed/news_category.npy")
    X_real = detect.real_user_features("data", "data/processed", "MINDsmall_train", cat, t, C)
    X_fake = detect.fake_user_features("data/processed/poison/gradient_cnn_sports_0.02_p5.npz", cat, t, C)
    iso = IsolationForest(contamination=0.01, random_state=0).fit(X_real)
    s_real = iso.score_samples(X_real)
    s_fake = iso.score_samples(X_fake)
    thr = np.quantile(s_real, 0.01)
    fig, ax = plt.subplots(figsize=(7, 4.0))
    bins = np.linspace(min(s_real.min(), s_fake.min()), max(s_real.max(), s_fake.max()), 60)
    ax.hist(s_real, bins=bins, density=True, alpha=0.55, color="#1f77b4", label=f"real users (n={len(s_real)})")
    ax.hist(s_fake, bins=bins, density=True, alpha=0.55, color="#d62728", label=f"fake users (n={len(s_fake)})")
    ax.axvline(thr, color="black", ls="--", lw=1, label="1% real-user threshold")
    ax.set_xlabel("Isolation Forest score (higher = more typical)")
    ax.set_ylabel("density")
    flagged = float((s_fake < thr).mean()) * 100
    ax.set_title(f"Stealth scores: {flagged:.1f}% of fakes fall below the threshold")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_stealth_scores.png", dpi=160)
    plt.close(fig)
    print(f"stealth: fakes flagged by IF at 1% real FPR = {flagged:.2f}%")


if __name__ == "__main__":
    fig_clean_noise()
    fig_seed_strip()
    fig_target_box()
    fig_collateral()
    fig_stealth_scores()
    print("wrote feedback figures to", OUT)
