"""
detect.py - stealth detectors for poisoned fake users (CPU only).

Unit of analysis is the USER. Real users: one per UserID in the train behaviors
(first impression), using the same four profile features as attack.py:
  hist_len, cat_entropy, repeat_rate, target_share (for the attacked target).
Fake users: one per fake history in a poison .npz (grouped by group_id).

Two detectors:
  1. Isolation Forest, unsupervised, fit on REAL users only. Threshold is set
     so that 1% of real users are flagged (the false-positive budget).
  2. Supervised logistic regression, real (0) vs fake (1), 5-fold cross-validated
     so every score is out-of-fold. Reported as ROC AUC, plus the fake flag rate
     at a threshold that flags 1% of real users.

Output (JSON, one per poison file): fake flag rates and real flag rates, so the
attack-success vs detection trade-off can be tabulated.

Usage:
  python src/detect.py --target sports --poison data/processed/poison/gradient_mf_sports_0.01_p5.npz
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attack import profile_features

FEATURES = ["hist_len", "cat_entropy", "repeat_rate", "target_share"]
FP_RATE = 0.01


def real_user_features(data_dir, out_dir, split, cat_label, t, num_categories):
    beh = pd.read_csv(os.path.join(data_dir, split, "behaviors.tsv"), sep="\t", header=None,
                      usecols=[1], quoting=3, dtype=str, keep_default_na=False)[1]
    first_group = beh.drop_duplicates(keep="first").index.values     # group id = behaviors row
    group = np.load(os.path.join(out_dir, f"{split}_group_id.npy"))
    hist = np.load(os.path.join(out_dir, f"{split}_history_idx.npy"), mmap_mode="r")
    uniq, first_row = np.unique(group, return_index=True)
    row_of = dict(zip(uniq, first_row))
    rows = [row_of[g] for g in first_group if g in row_of]
    feats = np.stack([profile_features(np.asarray(hist[r]), cat_label, t, num_categories)
                      for r in rows])
    return feats[feats[:, 0] > 0]                                    # drop empty histories


def fake_user_features(poison_path, cat_label, t, num_categories):
    p = np.load(poison_path)
    g = p["group_id"]
    uniq, first = np.unique(g, return_index=True)
    hist = p["history_idx"][first]
    return np.stack([profile_features(h, cat_label, t, num_categories) for h in hist])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--split", default="MINDsmall_train")
    ap.add_argument("--target", required=True)
    ap.add_argument("--poison", required=True, help="poison .npz from attack.py")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        cat2idx = json.load(f)
    t = cat2idx[args.target]
    num_categories = len(cat2idx)
    cat_label = np.load(os.path.join(args.out_dir, "news_category.npy"))

    X_real = real_user_features(args.data_dir, args.out_dir, args.split, cat_label, t, num_categories)
    X_fake = fake_user_features(args.poison, cat_label, t, num_categories)
    print(f"real users={len(X_real)} fake users={len(X_fake)}")

    # ---- 1. Isolation Forest, fit on real users only ----
    iforest = IsolationForest(contamination=FP_RATE, random_state=0).fit(X_real)
    real_flag_if = float((iforest.predict(X_real) == -1).mean())
    fake_flag_if = float((iforest.predict(X_fake) == -1).mean())

    # ---- 2. Supervised logistic regression, 5-fold out-of-fold scores ----
    X = np.vstack([X_real, X_fake])
    y = np.concatenate([np.zeros(len(X_real)), np.ones(len(X_fake))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    oof = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, oof))
    thr = np.quantile(oof[y == 0], 1 - FP_RATE)
    real_flag_sup = float((oof[y == 0] > thr).mean())
    fake_flag_sup = float((oof[y == 1] > thr).mean())

    result = {
        "poison": args.poison,
        "target": args.target,
        "n_real_users": int(len(X_real)),
        "n_fake_users": int(len(X_fake)),
        "iforest_real_flag_rate": real_flag_if,
        "iforest_fake_flag_rate": fake_flag_if,
        "supervised_auc": auc,
        "supervised_real_flag_rate": real_flag_sup,
        "supervised_fake_flag_rate": fake_flag_sup,
        "fake_feature_means": dict(zip(FEATURES, map(float, X_fake.mean(axis=0)))),
        "real_feature_means": dict(zip(FEATURES, map(float, X_real.mean(axis=0)))),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
