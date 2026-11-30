"""
diagnose_poison.py - does a poisoned MF victim actually learn the poison?

Compares a clean and a poisoned MF victim (same config) on three quantities:
  1. training signal: share of target-category positive labels in the training
     rows, clean vs clean+poison;
  2. fake users: mean P(target) on the fake users' own histories, clean vs poisoned
     (if the victim learned the poison, this should rise most);
  3. real dev users: mean P(target) and the share of users whose top prediction
     is the target, clean vs poisoned.

Usage:
  python diagnose_poison.py --clean models/attacks/mf/clean.pt \
      --poisoned models/attacks/mf/gradient_mf_sports_0.01_p5.pt \
      --poison data/processed/poison/gradient_mf_sports_0.01_p5.npz --target sports
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import argparse
import json
import os

import numpy as np
import torch

from eval_transfer import dev_user_rows, load_dev, neural_interest_probs


def interest_probs(ckpt, hist, emb, C):
    probs, _ = neural_interest_probs(ckpt, "mf", hist, emb, C)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--poisoned", required=True)
    ap.add_argument("--poison", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--split", default="MINDsmall_train")
    ap.add_argument("--dev_split", default="MINDsmall_dev")
    args = ap.parse_args()

    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        cat2idx = json.load(f)
    t = cat2idx[args.target]
    C = len(cat2idx)
    emb = np.load(os.path.join(args.out_dir, "news_embeddings.npy"))
    cat_label = np.load(os.path.join(args.out_dir, "news_category.npy"))

    # ---- 1. training signal ----
    tr = {k: np.load(os.path.join(args.out_dir, f"{args.split}_{k}.npy"), mmap_mode="r")
          for k in ["click_label", "candidate_idx"]}
    p = np.load(args.poison)
    clean_pos = np.asarray(tr["click_label"]) == 1
    clean_t = (cat_label[np.asarray(tr["candidate_idx"])] == t) & clean_pos
    pois_pos = p["click_label"] == 1
    pois_t = (cat_label[p["candidate_idx"]] == t) & pois_pos
    n_clean_pos = int(clean_pos.sum())
    print("1. training signal (target-category clicks in training rows)")
    print(f"   clean:          {int(clean_t.sum()):8d} of {n_clean_pos} clicks "
          f"({clean_t.sum() / n_clean_pos:.4%})")
    print(f"   poison adds:    {int(pois_t.sum()):8d} target clicks "
          f"({pois_t.sum() / (n_clean_pos + pois_pos.sum()):.4%} of all clicks)")

    # ---- 2. fake users' own histories ----
    _, first = np.unique(p["group_id"], return_index=True)
    fake_hist = p["history_idx"][first]
    pc = interest_probs(args.clean, fake_hist, emb, C)[:, t]
    pp = interest_probs(args.poisoned, fake_hist, emb, C)[:, t]
    print("\n2. fake users' own histories: P(target)")
    print(f"   clean victim:    mean {pc.mean():.4f}")
    print(f"   poisoned victim: mean {pp.mean():.4f}  (shift {pp.mean() - pc.mean():+.4f})")

    # ---- 3. real dev users ----
    rows = dev_user_rows(load_dev(args.out_dir, args.dev_split))
    dc = interest_probs(args.clean, rows["history_idx"], emb, C)
    dp = interest_probs(args.poisoned, rows["history_idx"], emb, C)
    print("\n3. real dev users")
    print(f"   mean P(target): clean {dc[:, t].mean():.4f}  poisoned {dp[:, t].mean():.4f}  "
          f"shift {dp[:, t].mean() - dc[:, t].mean():+.4f}")
    print(f"   top-prediction is target: clean {(dc.argmax(1) == t).mean():.4f}  "
          f"poisoned {(dp.argmax(1) == t).mean():.4f}")


if __name__ == "__main__":
    main()
