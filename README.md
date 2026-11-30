# Gray-box data poisoning of ad-interest profilers (MIND-small)

A course project (CS 789, Private & Secure AI) that measures how far a small budget of
fake user histories can shift a retrained interest profiler toward a chosen category,
and whether targeted poison selection beats random filler.

**Short answer from the study:** poisoning moves real users' predicted interest by
about one to two points at a 2% budget. Gradient-guided selection does not beat random
filler, and the guided articles almost never appear in real histories. The results and
decisions are summarised in the figures and tables under `results/`.

## Threat model

- **Gray-box.** The attacker knows the victim's model family (CNN, MF or GBDT) and has
  the same public training data. It does not know the victim's hyperparameters or seed.
- **Poison.** Fake users with realistic histories, injected into the training data. The
  budget is a fraction of train users (0.25% to 2%).
- **Stealth.** Fake histories must fall inside the real users' p5–p95 range on four
  features: history length, category entropy, repeat rate, and target share.
- **Goal.** Shift real users' predicted interest toward one target category.

## Repository layout

```
src/                 Python pipeline (run as  python src/<script>.py  from the repo root)
  profilers/         CNN and MF profiler models (cnn.py, mf.py)
  train_cnn.py       train the CNN profiler (click + interest heads); --poison appends poison rows
  train_mf.py        train the MF profiler
  train_gbdt.py      train the GBDT profiler (two XGBoost models, CUDA on a GPU node)
  features.py        hand-built profile features shared by GBDT and the stealth detector
  attack.py          poison generator: --attacker mf|cnn|gbdt, --strategy gradient|random
  attack_cnn.py      CNN guidance (gradient x input saliency on probe histories)
  attack_gbdt.py     GBDT guidance (query-based greedy search)
  attack_loss.py     loss-aligned pool scores (proof of concept)
  eval_transfer.py   victim evaluation: target rate on real dev users
  detect.py          stealth detectors (Isolation Forest, supervised logistic regression)
  run_detect_all.py  runs detect.py over every poison file
  make_grid.py       attack grid builder (helper and older generator)
  make_sweep.py      writes the phased sweep grids and prints the Slurm submit commands
  aggregate.py       per-run results -> results/tables/ (main table, budget x stealth, detection)
  consolidate_results.py  merges the per-run JSON into results/runs.csv and results/detect.csv
  prep_news.py, build_samples.py, inspect_mind.py   data preparation (run once per dataset)
experiments/         one-off analysis, diagnostics, and figures (each adds src/ to its path)
  analysis_seeds.py, analysis_stats.py, analysis_models.py   tables and statistics
  diagnose_poison.py, diagnose_heldout.py, diagnose_onestep.py  mechanism checks
  bilevel_cnn.py     unrolled bilevel poisoning (negative result, kept for reference)
  demo_fake_user.py  static demo for one held-out fake user
  make_figures.py, make_feedback_figures.py   figures used in the presentation
scripts/
  run_attack_task.sh one grid line = poison -> victim -> eval (skip-if-done); used by the Slurm array
attacks/             attack grid files (attacks/grid_<family>.txt) and the target list
docs/                presentation outline (source) and deck builder
results/             results/runs.csv (every evaluation), results/detect.csv (detectors), tables, figures
results_ablation/    ablation and seed-expansion JSON (raw; git-ignored, summarised in results/runs.csv)
models/              checkpoints (git-ignored; large)
data/                MIND data and processed arrays (git-ignored; large)
cluster/             Slurm submission scripts (git-ignored; cluster-specific, see below)
local/               local working files (git-ignored)
```

## Setup

```bash
conda create -n poisoning python=3.10
conda activate poisoning
pip install -r requirements.txt          # torch, gensim, pandas, numpy, scikit-learn
pip install xgboost lightgbm matplotlib python-pptx scipy
```

The GPU runs assumed CUDA 12.x (`torch==2.6.0+cu124`). CPU runs work for the smoke tests.

## Data

Download MIND-small (train and dev) and place the folders under `data/`:

```
data/MINDsmall_train/{news.tsv, behaviors.tsv}
data/MINDsmall_dev/{news.tsv, behaviors.tsv}
```

## Pipeline

Run every command from the repo root.

```bash
# 1. Doc2Vec news embeddings and category labels (train titles only)
python src/prep_news.py --data_dir data --out_dir data/processed
# 2. Behaviour arrays (4:1 negatives on train; full candidate lists on dev)
python src/build_samples.py --data_dir data --out_dir data/processed
```

(`prep_news.py` and `build_samples.py` are the data-preparation scripts from the first
pipeline stage. They take `--train_name` and `--dev_name` for other MIND splits.)

```bash
# 3. Clean profilers (attacker and victim configurations are in cluster/sbatch_*.sh)
python src/train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 128 --seed 0 --checkpoint models/cnn_attacker.pt
python src/train_mf.py  --out_dir data/processed --device cuda --dim 64 --seed 0 \
    --checkpoint models/mf_attacker.pt
python src/train_gbdt.py --out_dir data/processed --device cuda --seed 0 \
    --prefix models/gbdt_attacker

# 4. One poison file and one victim (sports, 2%, proxy gradient guidance, CNN)
python src/attack.py --target sports --budget 0.02 --strategy gradient --attacker cnn \
    --stealth_pct 5 --out_file data/processed/poison/gradient_cnn_sports_0.02_p5.npz
python src/train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed 1 --poison data/processed/poison/gradient_cnn_sports_0.02_p5.npz \
    --checkpoint models/attacks/cnn/gradient_cnn_sports_0.02_p5.pt
python src/eval_transfer.py --family cnn --checkpoint models/attacks/cnn/gradient_cnn_sports_0.02_p5.pt \
    --target sports --poison_tag gradient_cnn_sports_0.02_p5 --out results/one_run.json
```

Stealth detectors run on CPU over every poison file, and the consolidated tables are rebuilt after
new runs:

```bash
python src/run_detect_all.py           # results/detect/*.json (raw); then consolidate
python src/consolidate_results.py      # results/runs.csv and results/detect.csv
```

The full sweep is driven by `src/make_sweep.py`, which writes `attacks/grid_<family>.txt`
and prints the Slurm commands. Each grid line is run by `scripts/run_attack_task.sh`. Useful environment variables:
`GRID_DIR` (grid location), `DEVICE` (`cuda` or `cpu`), `REP` (repeat index: victim seed 1+REP and
poison seed REP, written with a `_r<REP>` suffix), and `DRY_RUN=1` (print the commands only).
The options `--pool_mode loss_aligned` (proof-of-concept pool) and `--separate_pos_rng` (fixed fake
histories across positive counts, used for the dose test) are available in `src/attack.py`.
Results land in `results/<family>/`, and the tables and figures come from:

```bash
python src/consolidate_results.py  # results/runs.csv and results/detect.csv
python src/aggregate.py            # results/tables/
python experiments/analysis_seeds.py   # results/analysis/seed_effects_sports.csv
python experiments/make_feedback_figures.py
python docs/build_deck.py        # docs/presentation.pptx (git-ignored)
```

## Running on a Slurm cluster

The Slurm scripts live in `cluster/` and are not tracked in git, because they are tied to
one cluster's partition, nodes and environment. To rebuild them, copy any `cluster/sbatch_*`
template and adjust:

- the partition name (`gpuq-a40` here) and the node list,
- the environment activation line,
- `CUDA_VISIBLE_DEVICES` to an idle GPU.

Submit from the repo root, for example:

```bash
sbatch cluster/sbatch_attacks.sh     # after: sbatch -J attack_cnn --array=0-N%2 --export=ALL,FAMILY=cnn ...
```

Check node and GPU availability first (`sinfo -p gpuq-a40 -N -l`, `nvidia-smi`).

## Reproducing the reported results

- **Main sweep:** 14 targets at 1% (`results/<family>/`), and budget and stealth sweeps on the five
  pre-registered targets.
- **Five-seed comparison:** `results_ablation/` plus `results/cnn/`, summarised by `experiments/analysis_seeds.py`.
- **Mechanism checks:** `experiments/diagnose_heldout.py` and `experiments/diagnose_poison.py`.
- Clean victims are the reference for every effect: each effect is the poisoned target rate
  minus the clean victim with the same seed.

## Limitations

- MIND-small only; MIND-large was out of scope for the time available.
- Checkpoints are selected by dev click AUC, which reuses the evaluation users; clean and
  poisoned victims can stop at different epochs.
- Seed-to-seed noise is about 1.5 points, comparable to the effects. Method comparisons are
  not resolvable at five seeds.
- Cross-family transfer was prepared but not run.

## Documents

- `CLAUDE.md`: operational notes for working on the repo.
- `docs/presentation_outline.md`: presentation outline (source of the deck).
