"""
analysis_models.py - analyses 1 and 2 on the clean and poisoned victims (sports, 2%,
proxy gradient poison), for CNN, MF and GBDT.

  1. Target-article ranking on every MIND-small dev impression (click head):
     - mean percentile rank of target-category candidates (lower = ranked higher);
     - top-1 target rate: among impressions that contain a target candidate, the
       fraction whose top-scored candidate is a target article.
  2. Category displacement in the interest head (dev users, one row per impression):
     mean predicted probability per category, clean vs poisoned, and the change.

Outputs: results/analysis/ranking.csv and results/analysis/displacement.csv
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


def load_train_clicks(poison=None):
    cand = np.load(f"{OUT}/MINDsmall_train_candidate_idx.npy")
    click = np.load(f"{OUT}/MINDsmall_train_click_label.npy")
    if poison:
        p = np.load(poison)
        cand = np.concatenate([cand, p["candidate_idx"]])
        click = np.concatenate([click, p["click_label"]])
    return cand, click


def gbdt_click_scores(prefix, rows, poison):
    """Click scores for every dev row, with the same popularity the victim was trained on."""
    cand, click = load_train_clicks(poison)
    clicks = np.bincount(cand[click == 1], minlength=emb.shape[0])
    popularity = np.log1p(clicks).astype(np.float32)
    user_X, cand_X = build_features(rows["history_idx"], rows["candidate_idx"], emb, cat_label,
                                    C, popularity)
    X = np.hstack([user_X, cand_X])
    meta = json.load(open(f"{prefix}_meta.json"))
    booster = xgb.Booster()
    booster.load_model(f"{prefix}_click.json")
    it = meta.get("click_best_iteration", None)
    rng_it = (0, it + 1) if it is not None else None
    return booster.predict(xgb.DMatrix(X), iteration_range=rng_it) if rng_it else booster.predict(xgb.DMatrix(X))


@torch.no_grad()
def neural_click_scores(ckpt, family, rows):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    if family == "cnn":
        from profilers.cnn import CNNSurrogate as M
        model = M(emb, C, filters=a["filters"], freeze_embeddings=True)
    else:
        model = MFSurrogate(ck["num_news_rows"], ck["num_categories"], dim=a["dim"])
    model.load_state_dict(ck["model_state"])
    model.eval()
    H = torch.from_numpy(rows["history_idx"]).long()
    Cd = torch.from_numpy(rows["candidate_idx"]).long()
    out = []
    for s in range(0, len(H), 65536):
        logit, _ = model(H[s:s + 65536], Cd[s:s + 65536])
        out.append(logit.numpy())
    return np.concatenate(out)


def ranking_metrics(scores, rows):
    df = pd.DataFrame({"g": rows["group_id"], "s": scores,
                       "is_t": cat_label[rows["candidate_idx"]] == t})
    df["n"] = df.groupby("g")["s"].transform("size")
    df["pct"] = df.groupby("g")["s"].rank(ascending=False, method="average") / df["n"]
    mean_pct = float(df.loc[df.is_t, "pct"].mean())
    has_t = df.groupby("g")["is_t"].any()
    top = df.loc[df.groupby("g")["s"].idxmax()].set_index("g")["is_t"]
    top1 = float(top[has_t[has_t].index].mean())
    return mean_pct, top1


def main():
    dev = load_dev(OUT, "MINDsmall_dev")
    users = dev_user_rows(dev)
    rank_rows, disp_rows = [], []
    interest_probs = {}

    for fam, paths in VARIANTS.items():
        for variant in ["clean", "proxy"]:
            prefix_or_ck = paths[variant]
            poison = None if variant == "clean" else paths["poison_proxy"]
            # ---- 1. click ranking on all dev rows ----
            if fam == "gbdt":
                s = gbdt_click_scores(prefix_or_ck, dev, poison)
            else:
                s = neural_click_scores(prefix_or_ck, fam, dev)
            mean_pct, top1 = ranking_metrics(s, dev)
            rank_rows.append({"family": fam, "variant": variant,
                              "mean_percentile_target_candidates": round(mean_pct, 5),
                              "top1_target_rate": round(top1, 5)})
            print(f"[rank] {fam:5s} {variant:5s} mean_pct={mean_pct:.4f} top1={top1:.4f}", flush=True)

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

    pd.DataFrame(rank_rows).to_csv(f"{RES}/ranking.csv", index=False)
    disp = pd.DataFrame(disp_rows)
    disp.to_csv(f"{RES}/displacement.csv", index=False)
    print("\nranking:")
    print(pd.DataFrame(rank_rows).to_string(index=False))
    print("\ndisplacement (largest change per family):")
    for fam in VARIANTS:
        d = disp[disp.family == fam].sort_values("change")
        print(f"  {fam}: lost most -> " + ", ".join(f"{r.category} {r.change:+.4f}" for r in d.head(3).itertuples())
              + " | gained most -> " + ", ".join(f"{r.category} {r.change:+.4f}" for r in d.tail(2).itertuples()))


if __name__ == "__main__":
    main()
