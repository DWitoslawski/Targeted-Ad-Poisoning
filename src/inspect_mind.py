"""
inspect_mind.py - read-only summary of a MIND download.

Usage:
    python inspect_mind.py /path/to/folder

The folder may contain news.tsv / behaviors.tsv directly, or sub-folders
(e.g. train/ and dev/) that each contain them. Paste the full output back.
"""
import os
import sys

import numpy as np
import pandas as pd

NEWS_COLS = ["NewsID", "Category", "SubCategory", "Title", "Abstract",
             "URL", "TitleEntities", "AbstractEntities"]
BEH_COLS = ["ImpressionID", "UserID", "Time", "History", "Impressions"]


def find_splits(root):
    """Return {split_name: {'news': path, 'behaviors': path}} for every folder
    that has a behaviors.tsv."""
    splits = {}
    for dirpath, _, files in os.walk(root):
        if "behaviors.tsv" in files:
            name = os.path.relpath(dirpath, root)
            name = "." if name == "." else name
            splits[name] = {
                "behaviors": os.path.join(dirpath, "behaviors.tsv"),
                "news": os.path.join(dirpath, "news.tsv") if "news.tsv" in files else None,
            }
    return splits


def pct(a, qs=(50, 90, 99, 100)):
    a = np.asarray(a)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs} if len(a) else {}


def read_tsv(path, cols):
    first = open(path, encoding="utf-8").readline()
    print(f"  first line: {first[:150].strip()!r}")
    df = pd.read_csv(path, sep="\t", header=None, quoting=3,
                     dtype=str, keep_default_na=False)
    print(f"  columns found: {df.shape[1]} (expected {len(cols)})")
    if df.shape[1] == len(cols):
        df.columns = cols
    return df


def inspect_news(path):
    print(f"\n--- news: {path}")
    df = read_tsv(path, NEWS_COLS)
    print(f"  rows: {len(df)}  unique NewsID: {df['NewsID'].nunique()}")
    empty_title = (df["Title"].str.strip() == "").mean()
    empty_abs = (df["Abstract"].str.strip() == "").mean()
    print(f"  empty titles: {empty_title:.2%}   empty abstracts: {empty_abs:.2%}")
    tl = df["Title"].str.split().str.len()
    al = df["Abstract"].str.split().str.len()
    print(f"  title words: {pct(tl)}")
    print(f"  abstract words: {pct(al)}")
    print(f"  categories: {df['Category'].nunique()}  subcategories: {df['SubCategory'].nunique()}")
    print("  category counts:")
    print(df["Category"].value_counts().to_string())
    return set(df["NewsID"])


def inspect_behaviors(path, news_ids):
    print(f"\n--- behaviors: {path}")
    df = read_tsv(path, BEH_COLS)
    print(f"  rows (impressions): {len(df)}  unique users: {df['UserID'].nunique()}")
    print(f"  time range: {df['Time'].min()}  ->  {df['Time'].max()}")

    hist = df["History"].str.split()
    hl = hist.str.len()
    print(f"  empty history: {(hl == 0).mean():.2%}")
    print(f"  history length: {pct(hl)}")

    imps = df["Impressions"].str.split()
    il = imps.str.len()
    print(f"  candidates per impression: {pct(il)}")

    toks = imps.explode().dropna()
    has_label = toks.str.contains(r"-[01]$").mean()
    print(f"  impression tokens with -0/-1 label suffix: {has_label:.2%}")
    if has_label > 0.99:
        labels = toks.str[-1].astype(int)
        print(f"  click rate: {labels.mean():.3%}  "
              f"(positives: {int(labels.sum())}, negatives: {int((1 - labels).sum())})")
        pos_per_imp = imps.apply(lambda xs: sum(t.endswith("-1") for t in xs))
        print(f"  clicks per impression: {pct(pos_per_imp)}")
    else:
        print("  NOTE: labels missing - this split cannot be used for evaluation")

    if news_ids is not None:
        hist_ids = hist.explode().dropna()
        cand_ids = toks.str.replace(r"-[01]$", "", regex=True)
        print(f"  history IDs found in news.tsv: {hist_ids.isin(news_ids).mean():.2%}")
        print(f"  candidate IDs found in news.tsv: {cand_ids.isin(news_ids).mean():.2%}")
    return set(df["UserID"])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    splits = find_splits(root)
    if not splits:
        sys.exit(f"No behaviors.tsv found under {root}")

    print("Splits found:")
    for name, p in splits.items():
        print(f"  {name}: {p}")

    users = {}
    for name, p in splits.items():
        print(f"\n{'=' * 60}\nSPLIT: {name}\n{'=' * 60}")
        ids = inspect_news(p["news"]) if p["news"] else None
        users[name] = inspect_behaviors(p["behaviors"], ids)

    names = list(users)
    if len(names) > 1:
        print(f"\n{'=' * 60}\nUSER OVERLAP BETWEEN SPLITS")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                inter = len(users[names[i]] & users[names[j]])
                print(f"  {names[i]} vs {names[j]}: {inter} shared users")

    print("\nOther files in the folder:")
    for dirpath, _, files in os.walk(root):
        for f in files:
            fp = os.path.join(dirpath, f)
            print(f"  {os.path.relpath(fp, root)}  ({os.path.getsize(fp) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
