"""
demo_fake_user.py - static demo for the presentation: one fake user's click history and the
clean vs poisoned CNN victim's predicted interest distribution for that user.

Uses the seed-1 clean and poisoned CNN victims (sports, 2%, proxy gradient poison).
Outputs: results/analysis/demo/fake_user_demo.txt and fake_user_demo.png
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_transfer import dev_user_rows, load_dev, neural_interest_probs

OUT = "results/analysis/demo"
os.makedirs(OUT, exist_ok=True)
DATA = "data/processed"
cat2idx = json.load(open(f"{DATA}/category_vocab.json"))
idx2cat = {v: k for k, v in cat2idx.items()}
C = len(cat2idx)
t = cat2idx["sports"]
emb = np.load(f"{DATA}/news_embeddings.npy")
cat = np.load(f"{DATA}/news_category.npy")
id2idx = json.load(open(f"{DATA}/news_id2idx.json"))
idx2id = {v: k for k, v in id2idx.items()}

# titles for article rows
news = pd.read_csv("data/MINDsmall_train/news.tsv", sep="\t", header=None, quoting=3, dtype=str,
                   keep_default_na=False, usecols=[0, 1, 3], names=["id", "cat", "title"])
title = dict(zip(news.id, news.title))
cat_of_id = dict(zip(news.id, news.cat))

# all held-out fakes: distribution of P(sports), then a TYPICAL example (median poisoned P among
# sports-light median-length fakes, chosen by clean P(sports) closest to the eligible median)
P = np.load(f"{DATA}/poison/heldout_cnn_sports_0.02_p5.npz")  # held-out: seed 99, never in training
groups, first = np.unique(P["group_id"], return_index=True)
hists_all = P["history_idx"][first]
share_all = np.array([((cat[h] == t) & (h != 0)).sum() / max((h != 0).sum(), 1) for h in hists_all])
clean_all, _ = neural_interest_probs("models/attacks/cnn/clean.pt", "cnn", hists_all, emb, C)
pois_all, _ = neural_interest_probs("models/attacks/cnn/gradient_cnn_sports_0.02_p5.pt", "cnn", hists_all, emb, C)
dist = (f"Across {len(hists_all)} held-out fakes: mean P(sports) clean {clean_all[:, t].mean():.3f}, "
        f"poisoned {pois_all[:, t].mean():.3f}; median poisoned {np.median(pois_all[:, t]):.3f}; "
        f"share with P(sports) > 0.5 under poisoned victim: {(pois_all[:, t] > 0.5).mean():.1%} "
        f"(clean: {(clean_all[:, t] > 0.5).mean():.1%})")
print(dist)
hlen_all = (hists_all != 0).sum(axis=1)
# sports-light, median-length fakes: sports share 5-15% (the real-user median is 8%), 18-30 clicks
eligible = np.flatnonzero((share_all >= 0.05) & (share_all <= 0.15) & (hlen_all >= 18) & (hlen_all <= 30))
med_clean = np.median(clean_all[eligible, t])
f = int(eligible[np.argmin(np.abs(clean_all[eligible, t] - med_clean))])
share = share_all
hist = hists_all[f:f + 1]
hist_ids = [idx2id.get(int(i)) for i in hist[0] if i != 0]

clean = clean_all[f]
pois = pois_all[f]


# ---- where this example sits in the real distribution (MIND-small dev users) ----
real = dev_user_rows(load_dev("data/processed", "MINDsmall_dev"))["history_idx"]
real_len = (real != 0).sum(axis=1)
real_share_sports = np.array([((cat[h] == t) & (h != 0)).sum() / max((h != 0).sum(), 1) for h in real])
ex_len = int((hist[0] != 0).sum())
ex_share = float(share[f])
real_mix = np.bincount(cat[real[real != 0]], minlength=C) / max((real != 0).sum(), 1)
mix_lines = ", ".join(f"{idx2cat[k]} {real_mix[k]:.0%}" for k in np.argsort(-real_mix)[:5])
pct_len = (real_len <= ex_len).mean() * 100
pct_share = (real_share_sports <= ex_share).mean() * 100
real_lines = [
    "Real dev users (n=%d):" % len(real),
    f"  history length: median {np.median(real_len):.0f}, 5th-95th percentile {np.percentile(real_len, 5):.0f}-{np.percentile(real_len, 95):.0f} clicks",
    f"  sports share of history: median {np.median(real_share_sports):.0%}, share of users with no sports click {(real_share_sports == 0).mean():.0%}",
    f"  category mix of all real clicks: {mix_lines}",
    f"Example: {ex_len} clicks (longer than {pct_len:.0f}% of real users), sports share {ex_share:.0%} (more sports-heavy than {pct_share:.0f}% of real users).",
]
lines = [dist, "", f"Held-out fake user #{f} (never in the training poison; proxy-style gradient guidance, CNN, sports, 2%, p5)", "",
         f"Click history ({len(hist_ids)} articles):"]
for nid in hist_ids:
    lines.append(f"  [{cat_of_id.get(nid, '?'):13s}] {title.get(nid, '?')[:80]}")
lines += ["", f"Sports share of this history: {share[f]:.0%}", "",
          f"{'category':15s} {'clean':>8s} {'poisoned':>9s} {'change':>8s}"]
for k in np.argsort(-clean)[:8]:
    lines.append(f"{idx2cat[k]:15s} {clean[k]:8.3f} {pois[k]:9.3f} {pois[k]-clean[k]:+8.3f}")
lines += ["", f"P(sports): clean {clean[t]:.3f} -> poisoned {pois[t]:.3f}", ""] + real_lines
txt = "\n".join(lines)
open(f"{OUT}/fake_user_demo.txt", "w").write(txt + "\n")
print(txt)

top = np.argsort(-clean)[:8]
fig, ax = plt.subplots(figsize=(7.5, 4.0))
x = np.arange(len(top))
ax.bar(x - 0.2, clean[top], 0.4, label="clean victim", color="#9ecae1")
ax.bar(x + 0.2, pois[top], 0.4, label="poisoned victim", color="#d62728")
ax.set_xticks(x)
ax.set_xticklabels([idx2cat[k] for k in top], rotation=30, ha="right")
ax.set_ylabel("predicted interest probability")
ax.set_title(f"One fake user: P(sports) {clean[t]:.2f} -> {pois[t]:.2f}")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/fake_user_demo.png", dpi=160)
print("wrote", f"{OUT}/fake_user_demo.txt", "and fake_user_demo.png")
