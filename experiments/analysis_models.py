"""
analysis_models.py - category displacement on the clean and poisoned victims (sports, 2%,
proxy gradient poison), for CNN, MF and GBDT.

Mean predicted probability per category on dev users (one row per impression), clean vs
poisoned, and the change.

Outputs: results/analysis/displacement.csv
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import json
import os

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from eval_transfer import dev_user_rows, gbdt_interest_probs, load_dev, neural_interest_probs
from features import build_features
from profilers.cnn import CNNSurrogate  # noqa: F401  (ensures models package imports)
from profilers.mf import MFSurrogate

OUT = "data/processed"
RES = "results/analysis"
os.makedirs(RES, exist_ok=True)
TARGET = "sports"
cat2idx = json.load(open(f"{OUT}/category_vocab.json"))
t = cat2idx[TARGET]
C = len(cat2idx)
emb = np.load(f"{OUT}/news_embeddings.npy")
cat_label = np.load(f"{OUT}/news_category.npy")

VARIANTS = {
    "cnn": {"clean": "models/attacks/cnn/clean.pt",
            "proxy": "models/attacks/cnn/gradient_cnn_sports_0.02_p5.pt",
            "poison_proxy": f"{OUT}/poison/gradient_cnn_sports_0.02_p5.npz"},
    "mf": {"clean": "models/attacks/mf/clean.pt",
           "proxy": "models/attacks/mf/gradient_mf_sports_0.02_p5.pt",
           "poison_proxy": f"{OUT}/poison/gradient_mf_sports_0.02_p5.npz"},
    "gbdt": {"clean": "models/attacks/gbdt/clean",
             "proxy": "models/attacks/gbdt/gradient_gbdt_sports_0.02_p5",
             "poison_proxy": f"{OUT}/poison/gradient_gbdt_sports_0.02_p5.npz"},
}


def main():
    dev = load_dev(OUT, "MINDsmall_dev")
    users = dev_user_rows(dev)
    disp_rows = []
    interest_probs = {}

    for fam, paths in VARIANTS.items():
        for variant in ["clean", "proxy"]:
            prefix_or_ck = paths[variant]
            poison = None if variant == "clean" else paths["poison_proxy"]
            # ---- 2. interest distribution on dev users ----
            if fam == "gbdt":
                probs, _ = gbdt_interest_probs(prefix_or_ck, users, emb, cat_label, C)
            else:
                probs, _ = neural_interest_probs(prefix_or_ck, fam, users["history_idx"], emb, C)
            interest_probs[(fam, variant)] = probs

    for fam in VARIANTS:
        c = interest_probs[(fam, "clean")].mean(axis=0)
        p = interest_probs[(fam, "proxy")].mean(axis=0)
        cats = sorted(cat2idx, key=lambda k: cat2idx[k])
        for name in cats:
            k = cat2idx[name]
            disp_rows.append({"family": fam, "category": name,
                              "clean_mean_p": round(float(c[k]), 5),
                              "poisoned_mean_p": round(float(p[k]), 5),
                              "change": round(float(p[k] - c[k]), 5)})

    disp = pd.DataFrame(disp_rows)
    disp.to_csv(f"{RES}/displacement.csv", index=False)
    print("\ndisplacement (largest change per family):")
    for fam in VARIANTS:
        d = disp[disp.family == fam].sort_values("change")
        print(f"  {fam}: lost most -> " + ", ".join(f"{r.category} {r.change:+.4f}" for r in d.head(3).itertuples())
              + " | gained most -> " + ", ".join(f"{r.category} {r.change:+.4f}" for r in d.tail(2).itertuples()))


if __name__ == "__main__":
    main()
