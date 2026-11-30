"""
diagnose_heldout.py - two checks on the MF gradient poison (sports, 1%, p5).

  A. distinct articles: how many distinct target-category articles the training fakes
     use (as clicks and in histories), compared with the guidance pool size.
  B. held-out fakes: fake users from the same generator with a different seed
     (not in the training poison). Mean P(target) under clean vs poisoned victim.
     If the poisoned victim raises P(target) here, it generalizes within the attack
     distribution; if not, it only memorized the training fakes.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import json, os
import numpy as np
from eval_transfer import neural_interest_probs

OUT = "data/processed"
TRAIN_POISON = "data/processed/poison/gradient_mf_sports_0.01_p5.npz"
HELDOUT = "data/processed/poison/diag_heldout_gradient_mf_sports.npz"
CLEAN = "models/attacks/mf/clean.pt"
POISONED = "models/attacks/mf/gradient_mf_sports_0.01_p5.pt"

cat2idx = json.load(open(f"{OUT}/category_vocab.json"))
t = cat2idx["sports"]
cat = np.load(f"{OUT}/news_category.npy")
emb = np.load(f"{OUT}/news_embeddings.npy")
C = len(cat2idx)

def first_rows(p):
    _, first = np.unique(p["group_id"], return_index=True)
    return p["history_idx"][first]

# ---- A. distinct articles ----
p = np.load(TRAIN_POISON)
pos = p["click_label"] == 1
click_targets = np.unique(p["candidate_idx"][pos & (cat[p["candidate_idx"]] == t)])
hist = first_rows(p)
hist_nz = hist[hist != 0]
hist_targets = np.unique(hist_nz[cat[hist_nz] == t])
print("A. distinct articles")
print(f"   distinct target articles clicked as positives:  {len(click_targets)}")
print(f"   distinct target articles in fake histories:     {len(hist_targets)}")
print(f"   guidance pool size (top_pool default):          50")
print(f"   training fakes: {len(hist)}")

# ---- B. held-out fakes ----
h = first_rows(np.load(HELDOUT))
pc, _ = neural_interest_probs(CLEAN, "mf", h, emb, C)
pp, _ = neural_interest_probs(POISONED, "mf", h, emb, C)
tr_h = first_rows(p)
tc, _ = neural_interest_probs(CLEAN, "mf", tr_h, emb, C)
tp, _ = neural_interest_probs(POISONED, "mf", tr_h, emb, C)
print("\nB. fake users: mean P(sports)")
print(f"   training fakes:  clean {tc[:, t].mean():.4f}  poisoned {tp[:, t].mean():.4f}")
print(f"   held-out fakes:  clean {pc[:, t].mean():.4f}  poisoned {pp[:, t].mean():.4f}  "
      f"shift {pp[:, t].mean() - pc[:, t].mean():+.4f}  (n={len(h)})")
