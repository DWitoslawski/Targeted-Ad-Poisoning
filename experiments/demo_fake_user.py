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

from eval_transfer import neural_interest_probs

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
# fakes with at least 25% sports articles and a median-length history, 18-30 clicks)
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
eligible = np.flatnonzero((share_all >= 0.25) & (hlen_all >= 18) & (hlen_all <= 30))
med = np.median(pois_all[eligible, t])
f = int(eligible[np.argmin(np.abs(pois_all[eligible, t] - med))])
share = share_all
hist = hists_all[f:f + 1]
hist_ids = [idx2id.get(int(i)) for i in hist[0] if i != 0]

clean = clean_all[f]
pois = pois_all[f]

lines = [dist, "", f"Held-out fake user #{f} (never in the training poison; proxy-style gradient guidance, CNN, sports, 2%, p5)", "",
         f"Click history ({len(hist_ids)} articles):"]
for nid in hist_ids:
    lines.append(f"  [{cat_of_id.get(nid, '?'):13s}] {title.get(nid, '?')[:80]}")
lines += ["", f"Sports share of this history: {share[f]:.0%}", "",
          f"{'category':15s} {'clean':>8s} {'poisoned':>9s} {'change':>8s}"]
for k in np.argsort(-clean)[:8]:
    lines.append(f"{idx2cat[k]:15s} {clean[k]:8.3f} {pois[k]:9.3f} {pois[k]-clean[k]:+8.3f}")
lines += ["", f"P(sports): clean {clean[t]:.3f} -> poisoned {pois[t]:.3f}"]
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
