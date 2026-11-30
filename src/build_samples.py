"""
build_samples.py

Turns MINDsmall_train/behaviors.tsv and MINDsmall_dev/behaviors.tsv into
fixed-size arrays for the CNN surrogate:

  history_idx    (N, HIST_LEN)  int64   padded news-embedding row indices
  candidate_idx  (N,)           int64   news-embedding row index of the candidate
  click_label    (N,)           float32 1.0 if clicked, 0.0 otherwise
  interest_label (N,)           int64   category of the candidate if clicked,
                                         else -100 (ignored by CrossEntropyLoss)
  group_id       (N,)           int64   which impression a row came from
                                         (needed for per-impression AUC/nDCG)

Train: positives + up to NEG_PER_POS sampled negatives per impression.
Dev:   every candidate kept (needed for correct ranking metrics).

Run:
    python build_samples.py --data_dir . --out_dir processed
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

BEH_COLS = ["ImpressionID", "UserID", "Time", "History", "Impressions"]
HIST_LEN = 50       # most recent N clicks kept per user (see inspect_mind.py percentiles:
                     # p50=19, p90=78 on MINDsmall -- 50 is a reasonable middle ground)
NEG_PER_POS = 4      # standard MIND negative-sampling ratio (as used by NPA/NAML/LSTUR)


def load_behaviors(path):
    return pd.read_csv(path, sep="\t", header=None, names=BEH_COLS,
                        quoting=3, dtype=str, keep_default_na=False)


def encode_history(hist_str, id2idx):
    ids = hist_str.split() if hist_str else []
    idx = [id2idx.get(i, 0) for i in ids][-HIST_LEN:]     # keep the most recent clicks
    idx = [0] * (HIST_LEN - len(idx)) + idx               # left-pad with 0
    return idx


def build_split(beh_df, id2idx, cat_label, negative_sample, rng):
    hist_rows, cand_rows, click_rows, interest_rows, group_rows = [], [], [], [], []
    for gi, row in enumerate(beh_df.itertuples(index=False)):
        hist_idx = encode_history(row.History, id2idx)
        tokens = row.Impressions.split() if row.Impressions else []
        pos, neg = [], []
        for t in tokens:
            nid, lab = t.rsplit("-", 1)
            idx = id2idx.get(nid, 0)
            (pos if lab == "1" else neg).append(idx)

        if negative_sample and neg:
            k = min(len(neg), NEG_PER_POS * max(len(pos), 1))
            keep_neg = list(rng.choice(neg, size=k, replace=False))
        else:
            keep_neg = neg   # dev: keep everything so per-impression AUC/nDCG is correct

        for idx in pos:
            hist_rows.append(hist_idx)
            cand_rows.append(idx)
            click_rows.append(1.0)
            interest_rows.append(int(cat_label[idx]))
            group_rows.append(gi)
        for idx in keep_neg:
            hist_rows.append(hist_idx)
            cand_rows.append(idx)
            click_rows.append(0.0)
            interest_rows.append(-100)
            group_rows.append(gi)

    return (np.array(hist_rows, dtype=np.int64),
            np.array(cand_rows, dtype=np.int64),
            np.array(click_rows, dtype=np.float32),
            np.array(interest_rows, dtype=np.int64),
            np.array(group_rows, dtype=np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out_dir", default="processed")
    ap.add_argument("--train_name", default="MINDsmall_train",
                     help="train split folder name under --data_dir "
                          "(use MINDlarge_train for the full dataset); also used "
                          "as the output file prefix, so small/large runs can "
                          "coexist in the same --out_dir")
    ap.add_argument("--dev_name", default="MINDsmall_dev",
                     help="dev split folder name under --data_dir "
                          "(use MINDlarge_dev for the full dataset)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    with open(os.path.join(args.out_dir, "news_id2idx.json")) as f:
        id2idx = json.load(f)
    cat_label = np.load(os.path.join(args.out_dir, "news_category.npy"))

    for split, negative_sample in [(args.train_name, True), (args.dev_name, False)]:
        beh = load_behaviors(os.path.join(args.data_dir, split, "behaviors.tsv"))
        arrs = build_split(beh, id2idx, cat_label, negative_sample, rng)
        names = ["history_idx", "candidate_idx", "click_label", "interest_label", "group_id"]
        for name, arr in zip(names, arrs):
            np.save(os.path.join(args.out_dir, f"{split}_{name}.npy"), arr)
        print(f"{split}: {len(arrs[0])} rows, click rate in sample = {float(arrs[2].mean()):.4f}, "
              f"impressions = {beh.shape[0]}")


if __name__ == "__main__":
    main()
