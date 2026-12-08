"""
make_sweep.py - writes the full attack sweep as Slurm-array grids, in priority order.

Each grid line:  kind strategy target budget stealth repeat
  kind      clean | poison
  strategy  gradient | random            (clean lines use '-')
  target    category name, or ALL        (clean lines evaluate every target)
  budget    fraction of train users
  stealth   stealth_pct (p-value of the feature range)
  repeat    repeat index r (victim seed 1+r, poison seed r)

Phases (run in this order, so the earlier ones finish first if time runs out):
  A  all eligible targets, 1% budget, p5, repeat 0            (all families)
  B  MF only: pre-registered 5 targets, budgets 0.25/0.5/2%, p5, repeat 0
  C  CNN and GBDT: pre-registered 5 targets, all budgets, p1 and p5,
     repeats 0-2 (phase-A lines are not repeated)

Gradient poison uses the same family's attacker. Random poison is the baseline.
Clean victims: one per family per repeat.

Usage:
  python src/make_sweep.py            # writes attacks/grid_<family>.txt and targets.txt
"""
import argparse
import json
import os

import pandas as pd

from make_grid import eligible_categories

PREREG_TARGETS = ["sports", "foodanddrink", "finance", "travel", "weather"]
HOURS = {"mf": 1.8, "cnn": 0.25, "gbdt": 0.05}
TIME_LIMIT = {"mf": "03:00:00", "cnn": "01:00:00", "gbdt": "01:00:00"}
MAX_CONCURRENT = {"mf": 5, "cnn": 2, "gbdt": 1}     # per family: 5 mf + 2 cnn + 1 gbdt = 8 concurrent GPU tasks in our setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--split", default="MINDsmall_dev")
    ap.add_argument("--grid_dir", default="attacks")
    ap.add_argument("--min_dev_users", type=int, default=1000)
    ap.add_argument("--families", nargs="+", default=["mf", "cnn", "gbdt"])
    args = ap.parse_args()

    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        cat2idx = json.load(f)
    all_targets, _ = eligible_categories(args.data_dir, args.split, cat2idx, args.min_dev_users)
    missing = [t for t in PREREG_TARGETS if t not in all_targets]
    if missing:
        raise SystemExit(f"pre-registered targets not eligible: {missing}")
    os.makedirs(args.grid_dir, exist_ok=True)
    with open(os.path.join(args.grid_dir, "targets.txt"), "w") as f:
        f.write("\n".join(all_targets) + "\n")

    def poison(strategy, target, budget, stealth, rep):
        return f"poison {strategy} {target} {budget:g} {stealth:g} {rep}"

    summary = {}
    for fam in args.families:
        lines = []
        # ---- phase A: all targets, 1%, p5, repeat 0 (clean first, as the anchor) ----
        lines.append("clean - ALL - - 0")
        for t in all_targets:
            for s in ["random", "gradient"]:
                lines.append(poison(s, t, 0.01, 5, 0))
        phase_a = len(lines)

        # ---- phase B: MF only, pre-registered targets, other budgets, p5, repeat 0 ----
        if fam == "mf":
            for b in [0.0025, 0.005, 0.02]:
                for t in PREREG_TARGETS:
                    for s in ["random", "gradient"]:
                        lines.append(poison(s, t, b, 5, 0))
        phase_b = len(lines)

        # ---- phase C: CNN and GBDT, full grid over budgets, stealth, repeats ----
        if fam in ("cnn", "gbdt"):
            for rep in [1, 2]:
                lines.append(f"clean - ALL - - {rep}")
            for rep in [0, 1, 2]:
                for stealth in [5, 1]:
                    for b in [0.0025, 0.005, 0.01, 0.02]:
                        for t in PREREG_TARGETS:
                            for s in ["random", "gradient"]:
                                if rep == 0 and stealth == 5 and b == 0.01:
                                    continue            # already in phase A
                                lines.append(poison(s, t, b, stealth, rep))
        # ---- (MF repeats are out of scope for this sweep) ----

        path = os.path.join(args.grid_dir, f"grid_{fam}.txt")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        hours = len(lines) * HOURS[fam]
        summary[fam] = (len(lines), phase_a, phase_b, hours)
        print(f"{fam:5s} tasks={len(lines):4d} (A={phase_a}, B+ ={len(lines) - phase_a})  "
              f"est. GPU-hours={hours:6.1f}  -> {path}")

    total = sum(v[3] for v in summary.values())
    print(f"\ntotal est. GPU-hours={total:.1f}  (8 GPUs => ~{total / 8:.1f} h if fully used)")
    print("Phases are ordered within each grid; Slurm starts array tasks in index order.")
    print("\nSubmit (all three together; per-family concurrency keeps the 8 GPUs shared):")
    for fam in args.families:
        n = summary[fam][0]
        print(f"  sbatch -J attack_{fam} --time={TIME_LIMIT[fam]} --array=0-{n - 1}%{MAX_CONCURRENT[fam]} "
              f"--export=ALL,FAMILY={fam} cluster/sbatch_attacks.sh")


if __name__ == "__main__":
    main()
