"""
train_gbdt.py - GBDT profiler: two independent XGBoost models on the hand-built
features from features.py. Uses the GPU (device=cuda) on the cluster by default.

  click model     binary, on user + candidate features, trained on train rows
  interest model  multiclass, on user-only features, trained on clicked rows
                  (interest_label != -100)

Early stopping uses a 10% holdout of TRAIN impressions (click model) and of
TRAIN clicked rows (interest model). Dev is never used for stopping, so the
dev numbers stay an honest evaluation. --rounds is only an upper bound.

Metrics match train_cnn.py: per-impression AUC for clicks, accuracy for interest.

Attacker / victim pair (gray-box: same family, different config and seed):
    python src/train_gbdt.py --seed 0 --max_depth 6 --prefix models/gbdt_attacker
    python src/train_gbdt.py --seed 1 --max_depth 8 --lr 0.03 --prefix models/gbdt_victim

CPU fallback (login node, no GPU):  --device cpu
"""
import argparse
import json
import os

import numpy as np
import torch
import xgboost as xgb

from features import build_features
from train_cnn import group_auc, load_samples


def load_split(out_dir, split, poison=None):
    return load_samples(out_dir, split, poison)


def holdout_mask(keys, frac, rng):
    """True for rows whose key falls in a random `frac` of the unique keys."""
    uniq = np.unique(keys)
    chosen = rng.choice(uniq, size=max(1, int(len(uniq) * frac)), replace=False)
    return np.isin(keys, chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--train_split", default="MINDsmall_train")
    ap.add_argument("--dev_split", default="MINDsmall_dev")
    ap.add_argument("--max_depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=5000,
                    help="upper bound on boosting rounds; early stopping normally ends earlier")
    ap.add_argument("--early_stopping_rounds", type=int, default=50)
    ap.add_argument("--holdout_frac", type=float, default=0.1)
    ap.add_argument("--min_child_weight", type=float, default=10.0)
    ap.add_argument("--colsample_bytree", type=float, default=0.9)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="'cuda' on the A40 nodes, 'cpu' on the login node")
    ap.add_argument("--poison", default=None,
                    help="optional .npz of poison rows appended to the training set")
    ap.add_argument("--prefix", default="models/gbdt_surrogate",
                    help="writes <prefix>_click.json, <prefix>_interest.json, <prefix>_meta.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    emb = np.load(os.path.join(args.out_dir, "news_embeddings.npy"))
    cat_label = np.load(os.path.join(args.out_dir, "news_category.npy"))
    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        num_categories = len(json.load(f))

    tr = load_split(args.out_dir, args.train_split, args.poison)
    dv = load_split(args.out_dir, args.dev_split)

    # popularity from TRAIN clicks only (no dev leakage)
    clicks = np.bincount(tr["candidate_idx"][tr["click_label"] == 1], minlength=emb.shape[0])
    popularity = np.log1p(clicks).astype(np.float32)

    tr_u, tr_c = build_features(tr["history_idx"], tr["candidate_idx"], emb, cat_label,
                                num_categories, popularity)
    dv_u, dv_c = build_features(dv["history_idx"], dv["candidate_idx"], emb, cat_label,
                                num_categories, popularity)
    X_tr = np.hstack([tr_u, tr_c])
    X_dv = np.hstack([dv_u, dv_c])

    common = dict(learning_rate=args.lr, max_depth=args.max_depth,
                  min_child_weight=args.min_child_weight,
                  colsample_bytree=args.colsample_bytree, subsample=args.subsample,
                  tree_method="hist", device=args.device, seed=args.seed, nthread=4)

    # ---- click model: early stopping on a holdout of train impressions ----
    hold = holdout_mask(tr["group_id"], args.holdout_frac, rng)
    d_fit = xgb.DMatrix(X_tr[~hold], label=tr["click_label"][~hold])
    d_hold = xgb.DMatrix(X_tr[hold], label=tr["click_label"][hold])
    click_model = xgb.train(dict(common, objective="binary:logistic", eval_metric="logloss"),
                            d_fit, num_boost_round=args.rounds,
                            evals=[(d_hold, "holdout")],
                            early_stopping_rounds=args.early_stopping_rounds, verbose_eval=False)
    click_iters = (0, click_model.best_iteration + 1)
    scores = click_model.predict(xgb.DMatrix(X_dv), iteration_range=click_iters)
    auc = group_auc(scores, dv["click_label"], dv["group_id"])

    # ---- interest model: user-only features on clicked rows, early stopping on holdout ----
    m = tr["interest_label"] != -100
    idx_m = np.flatnonzero(m)
    hold_i = holdout_mask(tr["group_id"][idx_m], args.holdout_frac, rng)
    d_int_fit = xgb.DMatrix(tr_u[idx_m[~hold_i]], label=tr["interest_label"][idx_m[~hold_i]])
    d_int_hold = xgb.DMatrix(tr_u[idx_m[hold_i]], label=tr["interest_label"][idx_m[hold_i]])
    interest_model = xgb.train(dict(common, objective="multi:softprob", num_class=num_categories,
                                    eval_metric="mlogloss"),
                               d_int_fit, num_boost_round=args.rounds,
                               evals=[(d_int_hold, "holdout")],
                               early_stopping_rounds=args.early_stopping_rounds,
                               verbose_eval=False)
    interest_iters = (0, interest_model.best_iteration + 1)

    dm = dv["interest_label"] != -100
    probs = interest_model.predict(xgb.DMatrix(dv_u[dm]), iteration_range=interest_iters)
    interest_acc = float((probs.argmax(axis=1) == dv["interest_label"][dm]).mean())

    print(f"click best_iter={click_model.best_iteration}  interest best_iter={interest_model.best_iteration}")
    print(f"dev_AUC={auc:.4f}  dev_interest_acc={interest_acc:.4f}  "
          f"(train rows={len(X_tr)}, interest rows={int(m.sum())}, device={args.device})")

    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)
    click_model.save_model(f"{args.prefix}_click.json")
    interest_model.save_model(f"{args.prefix}_interest.json")
    with open(f"{args.prefix}_meta.json", "w") as f:
        json.dump({"args": vars(args), "num_categories": num_categories,
                   "cand_cat_col": num_categories + 3,
                   "click_best_iteration": click_model.best_iteration,
                   "interest_best_iteration": interest_model.best_iteration,
                   "dev_auc": auc, "dev_interest_acc": interest_acc}, f, indent=2)
    print(f"Saved models to {args.prefix}_click.json / _interest.json")


if __name__ == "__main__":
    main()
