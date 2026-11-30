"""
prep_news.py

Reads MINDsmall_train/news.tsv and MINDsmall_dev/news.tsv, trains a Doc2Vec
model on the TRAIN article titles only (so dev vocabulary is never seen
during training), and saves:

  news_embeddings.npy   (num_news+1, dim) float32  -- row 0 = padding/unknown
  news_category.npy     (num_news+1,)     int64     -- category label per row
  news_id2idx.json      {NewsID: row index}
  category_vocab.json   {category name: label index}  (rare categories -> "other")
  doc2vec.model         the trained gensim model (for inspection / reuse)

Run:
    python prep_news.py --data_dir . --out_dir processed
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

NEWS_COLS = ["NewsID", "Category", "SubCategory", "Title", "Abstract",
             "URL", "TitleEntities", "AbstractEntities"]

TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text):
    if not isinstance(text, str):
        return []
    return TOKEN_RE.findall(text.lower())


def load_news(path):
    return pd.read_csv(path, sep="\t", header=None, names=NEWS_COLS,
                        quoting=3, dtype=str, keep_default_na=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out_dir", default="processed")
    ap.add_argument("--train_name", default="MINDsmall_train",
                     help="train split folder name under --data_dir "
                          "(use MINDlarge_train for the full dataset)")
    ap.add_argument("--dev_name", default="MINDsmall_dev",
                     help="dev split folder name under --data_dir "
                          "(use MINDlarge_dev for the full dataset)")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--min_count", type=int, default=2)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min_category_count", type=int, default=20,
                     help="train-set categories rarer than this are merged into 'other'")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_news = load_news(os.path.join(args.data_dir, args.train_name, "news.tsv"))
    dev_news = load_news(os.path.join(args.data_dir, args.dev_name, "news.tsv"))

    # union of articles across both splits, de-duplicated by NewsID (train wins on conflicts)
    all_news = pd.concat([train_news, dev_news]).drop_duplicates("NewsID", keep="first")
    all_news = all_news.reset_index(drop=True)
    print(f"Total unique articles (train+dev): {len(all_news)}")

    # ---- Doc2Vec trained on TRAIN titles only ----
    train_docs = [TaggedDocument(tokenize(t), [nid])
                  for nid, t in zip(train_news["NewsID"], train_news["Title"])]
    d2v = Doc2Vec(train_docs, vector_size=args.dim, window=args.window,
                  min_count=args.min_count, workers=os.cpu_count() or 1,
                  epochs=args.epochs, dm=1)
    print("Doc2Vec vocabulary size:", len(d2v.wv))

    # row 0 is reserved for padding / unknown article
    news_ids = list(all_news["NewsID"])
    id2idx = {nid: i + 1 for i, nid in enumerate(news_ids)}
    emb = np.zeros((len(news_ids) + 1, args.dim), dtype=np.float32)

    train_id_set = set(train_news["NewsID"])
    title_of = dict(zip(all_news["NewsID"], all_news["Title"]))
    for nid in news_ids:
        idx = id2idx[nid]
        if nid in train_id_set and nid in d2v.dv:
            emb[idx] = d2v.dv[nid]
        else:
            # dev-only article: infer a vector from the model trained on train titles
            emb[idx] = d2v.infer_vector(tokenize(title_of[nid]), epochs=args.epochs)

    # ---- category vocabulary (counts from train only; rare categories -> "other") ----
    cat_counts = train_news["Category"].value_counts()
    keep_cats = sorted(cat_counts[cat_counts >= args.min_category_count].index)
    cat2idx = {c: i for i, c in enumerate(keep_cats)}
    cat2idx["other"] = len(cat2idx)
    print("Kept categories:", keep_cats, "+ other ->", len(cat2idx), "classes total")

    cat_label = np.zeros(len(news_ids) + 1, dtype=np.int64)
    cat_of = dict(zip(all_news["NewsID"], all_news["Category"]))
    for nid, idx in id2idx.items():
        cat_label[idx] = cat2idx.get(cat_of.get(nid, "other"), cat2idx["other"])

    np.save(os.path.join(args.out_dir, "news_embeddings.npy"), emb)
    np.save(os.path.join(args.out_dir, "news_category.npy"), cat_label)
    with open(os.path.join(args.out_dir, "news_id2idx.json"), "w") as f:
        json.dump(id2idx, f)
    with open(os.path.join(args.out_dir, "category_vocab.json"), "w") as f:
        json.dump(cat2idx, f)
    d2v.save(os.path.join(args.out_dir, "doc2vec.model"))

    print("Saved embeddings:", emb.shape)
    print("Saved category labels:", cat_label.shape)


if __name__ == "__main__":
    main()
