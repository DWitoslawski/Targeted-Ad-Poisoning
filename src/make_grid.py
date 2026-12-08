"""
make_grid.py - builds the attack grid for the sweep (imported by make_sweep.py) and prints
the job count and estimated GPU time before anything is submitted.

One grid file per family: attacks/grid_<family>.txt, one task per line:
    kind strategy target budget stealth
  kind      clean (no poison) or poison
  strategy  gradient or random (clean lines use '-')
  target    category name (eligible categories only)
  budget    fraction of train users
  stealth   stealth_pct (p-value of the feature range)

Gray-box rule: gradient poison is crafted on the MF attacker, so it is only
generated for MF victims. Random poison is model-free and goes to every family.

Eligibility follows the project notes (minimum 1,000 dev users): every category except `other` with at least
--min_dev_users dev users who click it (default 1000).

Usage:
  python src/make_grid.py --data_dir data --split MINDsmall_dev \
      --budgets 0.0025 0.005 0.01 0.02 --stealth 5
"""
import argparse
import json
import os

import pandas as pd

# rough per-task GPU wall time (hours), from the trainers' observed runs
HOURS = {"mf": 1.8, "cnn": 0.25, "gbdt": 0.05}


def eligible_categories(data_dir, split, cat2idx, min_users):
    news = pd.read_csv(os.path.join(data_dir, split, "news.tsv"), sep="\t", header=None,
                       quoting=3, dtype=str, keep_default_na=False, usecols=[0, 1],
                       names=["NewsID", "Category"])
    cat = dict(zip(news.NewsID, news.Category))
    beh = pd.read_csv(os.path.join(data_dir, split, "behaviors.tsv"), sep="\t", header=None,
                      quoting=3, dtype=str, keep_default_na=False, usecols=[1, 4],
                      names=["UserID", "Impressions"])
    rows = set()
    for uid, imp in zip(beh.UserID, beh.Impressions):
        for tok in imp.split():
            nid, lab = tok.rsplit("-", 1)
            if lab == "1":
                rows.add((uid, cat.get(nid, "other")))
    counts = pd.Series([c for _, c in rows]).value_counts()
    return sorted(c for c in cat2idx if c != "other" and counts.get(c, 0) >= min_users), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--split", default="MINDsmall_dev")
    ap.add_argument("--min_dev_users", type=int, default=1000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.0025, 0.005, 0.01, 0.02])
    ap.add_argument("--stealth", type=float, nargs="+", default=[5.0])
    ap.add_argument("--targets", nargs="+", default=None,
                    help="restrict to these categories (default: all eligible)")
    ap.add_argument("--families", nargs="+", default=["mf", "cnn", "gbdt"])
    ap.add_argument("--grid_dir", default="attacks")
    args = ap.parse_args()

    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        cat2idx = json.load(f)
    targets, counts = eligible_categories(args.data_dir, args.split, cat2idx, args.min_dev_users)
    if args.targets:
        targets = [t for t in targets if t in args.targets]
    os.makedirs(args.grid_dir, exist_ok=True)

    print(f"eligible targets ({len(targets)}, >= {args.min_dev_users} users in {args.split}):")
    print("  " + ", ".join(f"{t} ({counts.get(t, 0)})" for t in targets))

    with open(os.path.join(args.grid_dir, "targets.txt"), "w") as f:
        f.write("\n".join(targets) + "\n")

    total_hours = 0.0
    for fam in args.families:
        # one clean task per family: trains the clean victim, evaluates every target
        lines = ["clean - ALL - -"]
        for stealth in args.stealth:
            for budget in args.budgets:
                for target in targets:
                    for strategy in ["random", "gradient"]:   # gradient: this family's attacker
                        lines.append(f"poison {strategy} {target} {budget:g} {stealth:g}")
        path = os.path.join(args.grid_dir, f"grid_{fam}.txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        hours = len(lines) * HOURS[fam]
        total_hours += hours
        print(f"{fam:5s} tasks={len(lines):4d}  est. GPU-hours={hours:7.1f}  -> {path}")

    print(f"total est. GPU-hours={total_hours:.1f}  "
          f"(with 5 concurrent GPUs: ~{total_hours / 5:.1f} h wall time)")
    print("Gradient poison uses the same family's attacker; random poison is the baseline.")
    print("\nFamilies can run in parallel: all arrays claim GPUs from the same per-GPU locks,")
    print("so together they never use more than the GPU pool (GPUS in run_attack_task.sh).")
    print("Per-family time limit and up to 5 concurrent tasks each:")
    limits = {"mf": "03:00:00", "cnn": "01:00:00", "gbdt": "01:00:00"}
    for fam in args.families:
        n = sum(1 for _ in open(os.path.join(args.grid_dir, f"grid_{fam}.txt")))
        print(f"  sbatch -J attack_{fam} --time={limits[fam]} --array=0-{n - 1}%8 "
              f"--export=ALL,FAMILY={fam} cluster/sbatch_attacks.sh")


if __name__ == "__main__":
    main()
