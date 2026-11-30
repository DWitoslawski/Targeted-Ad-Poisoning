"""
eval_transfer.py - measures the attack on a trained VICTIM model.

Targeted-misclassification metric, computed on real DEV users (never poisoned):
  target_rate     fraction of dev users whose predicted top interest category is t
  mean_p_target   mean predicted probability of category t across dev users
  victim_dev_auc  the victim's click AUC on dev (from its checkpoint), for context

Dev users are taken as one row per impression (the interest prediction depends
only on the user's history, so the first row of each impression is used).

Works for CNN and MF checkpoints (uses encode_user + interest_head) and GBDT
(XGBoost interest model on user-only features).

Usage:
  python src/eval_transfer.py --family cnn  --checkpoint models/cnn_victim.pt --target sports
  python src/eval_transfer.py --family mf   --checkpoint models/mf_victim.pt  --target sports \
      --poison_tag gradient_sports_0.01_p5 --out results/mf_gradient_sports.json
  python src/eval_transfer.py --family gbdt --prefix models/gbdt_victim --target sports
"""
import argparse
import json
import os

import numpy as np
import torch

from features import build_features
from profilers.cnn import CNNSurrogate
from profilers.mf import MFSurrogate


def dev_user_rows(dev_arrays):
    """One row per impression: first occurrence of each group_id."""
    _, first = np.unique(dev_arrays["group_id"], return_index=True)
    return {k: v[first] for k, v in dev_arrays.items()}


def load_dev(out_dir, split):
    keys = ["history_idx", "candidate_idx", "click_label", "interest_label", "group_id"]
    return {k: np.load(os.path.join(out_dir, f"{split}_{k}.npy")) for k in keys}


@torch.no_grad()
def neural_interest_probs(ckpt_path, family, hist, emb, num_categories):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    if family == "cnn":
        # CNN checkpoints do not store num_categories; take it from category_vocab.json
        model = CNNSurrogate(emb, num_categories, filters=a["filters"], freeze_embeddings=True)
    else:
        model = MFSurrogate(ck["num_news_rows"], ck["num_categories"], dim=a["dim"])
    model.load_state_dict(ck["model_state"])
    model.eval()
    out = []
    for s in range(0, len(hist), 4096):
        h = torch.from_numpy(hist[s:s + 4096])
        user_vec = model.encode_user(h)
        out.append(torch.softmax(model.interest_head(user_vec), dim=1).numpy())
    return np.concatenate(out), ck.get("best_dev_auc", float("nan"))


def gbdt_interest_probs(prefix, rows, emb, cat_label, num_categories):
    import json as _json
    import xgboost as xgb
    with open(f"{prefix}_meta.json") as f:
        meta = _json.load(f)
    booster = xgb.Booster()
    booster.load_model(f"{prefix}_interest.json")
    # user-only features do not depend on popularity; pass zeros for the candidate block
    pop = np.zeros(emb.shape[0], dtype=np.float32)
    user_X, _ = build_features(rows["history_idx"], rows["candidate_idx"], emb, cat_label,
                               num_categories, pop)
    best = meta["interest_best_iteration"]
    probs = booster.predict(xgb.DMatrix(user_X), iteration_range=(0, best + 1))
    return probs, meta.get("dev_auc", float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["cnn", "mf", "gbdt"], required=True)
    ap.add_argument("--checkpoint", default=None, help="cnn/mf victim .pt")
    ap.add_argument("--prefix", default=None, help="gbdt victim prefix (without _interest.json)")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--dev_split", default="MINDsmall_dev")
    ap.add_argument("--target", required=True)
    ap.add_argument("--poison_tag", default="clean",
                    help="label for the poison used to train this victim (clean = no poison)")
    ap.add_argument("--out", default=None, help="optional JSON file to write the result to")
    args = ap.parse_args()

    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        cat2idx = json.load(f)
    if args.target not in cat2idx:
        raise SystemExit(f"unknown target {args.target!r}")
    t = cat2idx[args.target]
    num_categories = len(cat2idx)
    emb = np.load(os.path.join(args.out_dir, "news_embeddings.npy"))
    cat_label = np.load(os.path.join(args.out_dir, "news_category.npy"))

    rows = dev_user_rows(load_dev(args.out_dir, args.dev_split))
    if args.family == "gbdt":
        if not args.prefix:
            raise SystemExit("--prefix is required for gbdt")
        probs, victim_auc = gbdt_interest_probs(args.prefix, rows, emb, cat_label, num_categories)
        victim = args.prefix
    else:
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for cnn/mf")
        probs, victim_auc = neural_interest_probs(args.checkpoint, args.family,
                                                  rows["history_idx"], emb, num_categories)
        victim = args.checkpoint

    pred = probs.argmax(axis=1)
    result = {
        "family": args.family,
        "victim": victim,
        "poison_tag": args.poison_tag,
        "target": args.target,
        "target_idx": t,
        "n_dev_users": int(len(probs)),
        "target_rate": float((pred == t).mean()),
        "mean_p_target": float(probs[:, t].mean()),
        "victim_dev_auc": float(victim_auc),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
