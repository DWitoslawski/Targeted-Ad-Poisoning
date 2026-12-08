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
CS789_Final_Report.pdf   the written report (ICML format)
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
  run_attack_task.sh one grid line = poison -> victim -> eval (skip-if-done)
  make_grid.py       attack grid builder (helper and older generator)
  make_sweep.py      writes the phased sweep grids
  aggregate.py       per-run results -> results/tables/all_effects.csv and detection_tradeoff.csv
  consolidate_results.py  merges the per-run JSON into results/runs.csv and results/detect.csv
  prep_news.py, build_samples.py, inspect_mind.py   data preparation (run once per dataset)
experiments/         one-off analysis, diagnostics, and figures (each adds src/ to its path)
  analysis_seeds.py, analysis_stats.py, analysis_models.py   tables and statistics
  diagnose_poison.py, diagnose_heldout.py, diagnose_onestep.py  mechanism checks
  bilevel_cnn.py     unrolled bilevel poisoning (negative result, kept for reference)
  demo_fake_user.py  static demo for one held-out fake user
  make_figures.py, make_feedback_figures.py   figures used in the report
attacks/             attack grid files (attacks/grid_<family>.txt) and the target list
results/             results/runs.csv (every evaluation), results/detect.csv (detectors), tables, figures
results_ablation/    ablation and seed-expansion JSON (raw; git-ignored, summarised in results/runs.csv)
cluster/             Slurm batch scripts for the GPU runs (see "Running on a Slurm cluster")
models/              checkpoints (git-ignored; large)
data/                MIND data and processed arrays (git-ignored; large)
```

## Setup

```bash
conda create -n poisoning python=3.10
conda activate poisoning
pip install -r requirements.txt          # torch, gensim, pandas, numpy, scikit-learn, xgboost, matplotlib, scipy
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
# 3. Clean attacker profilers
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

### Poison files used in the five-seed and mechanism checks

The sweep writes its own poison files. The loss-aligned, control, and dose poisons were made by
hand with the same generator, and the five-seed comparison and mechanism checks need them. Run
from the repo root:

```bash
# Loss-aligned pool (proof of concept: CNN sports, CNN weather, MF sports, and CNN pool sizes)
python src/attack.py --target sports --budget 0.02 --strategy gradient --attacker cnn --stealth_pct 5 \
    --pool_mode loss_aligned --out_file data/processed/poison/losspool_cnn_sports_0.02_p5.npz
python src/attack.py --target weather --budget 0.02 --strategy gradient --attacker cnn --stealth_pct 5 \
    --pool_mode loss_aligned --out_file data/processed/poison/losspool_cnn_weather_0.02_p5.npz
python src/attack.py --target sports --budget 0.02 --strategy gradient --attacker mf --stealth_pct 5 \
    --pool_mode loss_aligned --out_file data/processed/poison/losspool_mf_sports_0.02_p5.npz
for k in 200 500; do
  python src/attack.py --target sports --budget 0.02 --strategy gradient --attacker cnn --stealth_pct 5 \
      --pool_mode loss_aligned --top_pool $k --out_file data/processed/poison/losspool_cnn_sports_0.02_p5_pool$k.npz
done

# Control (same fake histories at each positive count) and dose (positive count changes the histories)
for k in 5 10 20; do
  python src/attack.py --target sports --budget 0.02 --strategy gradient --attacker cnn --stealth_pct 5 \
      --pos_per_fake $k --separate_pos_rng --out_file data/processed/poison/ctrl_cnn_sports_0.02_p5_pos$k.npz
  python src/attack.py --target sports --budget 0.02 --strategy gradient --attacker cnn --stealth_pct 5 \
      --pos_per_fake $k --out_file data/processed/poison/dose_cnn_sports_0.02_p5_pos$k.npz
done
```

Stealth detectors run on CPU over every poison file, and the consolidated tables are rebuilt after
new runs:

```bash
python src/run_detect_all.py           # results/detect/*.json (raw); then consolidate
python src/consolidate_results.py      # results/runs.csv and results/detect.csv
```

The full sweep is driven by `src/make_sweep.py`, which writes `attacks/grid_<family>.txt`.
Each grid line is run by `src/run_attack_task.sh`. Useful environment variables:
`GRID_DIR` (grid location), `DEVICE` (`cuda` or `cpu`), `REP` (repeat index: victim seed 1+REP and
poison seed REP, written with a `_r<REP>` suffix), and `DRY_RUN=1` (print the commands only).
The options `--pool_mode loss_aligned` (proof-of-concept pool) and `--separate_pos_rng` (fixed fake
histories across positive counts, used for the dose test) are available in `src/attack.py`.
Results land in `results/<family>/`, and the tables and figures come from:

```bash
python src/consolidate_results.py  # results/runs.csv and results/detect.csv
python src/aggregate.py            # results/tables/
python experiments/analysis_seeds.py   # results/analysis/seed_effects_sports.csv (five-seed table)
python experiments/make_feedback_figures.py
```

## Running on a Slurm cluster

The `cluster/` folder holds the batch scripts used for the GPU runs. Each one requests one GPU
(`--gres=gpu:1`), and Slurm sets `CUDA_VISIBLE_DEVICES`, so no GPU index or node is hard-coded.
Set `#SBATCH --partition` to your GPU partition (the scripts use `gpuq-a40`). Each script activates
the `poisoning` conda environment, so create it first (see Setup). Before submitting, create `logs/`
in the repo root, and run `sbatch` from the repo root (scripts `cd` to `$SLURM_SUBMIT_DIR`).

| Script | What it does | Needs first |
|---|---|---|
| `cluster/sbatch_cnn.sh` | Clean CNN attacker and victim (`models/cnn_attacker.pt`, `models/cnn_victim.pt`) | Steps 1–2 |
| `cluster/sbatch_mf.sh` | Clean MF attacker and victim | Steps 1–2 |
| `cluster/sbatch_gbdt.sh` | Clean GBDT attacker and victim (`models/gbdt_attacker_*`, `models/gbdt_victim_*`) | Steps 1–2 |
| `cluster/sbatch_attacks.sh` | Sweep array, one family per submission (`FAMILY`); optional `PER_GPU` (default 2) grid lines per GPU | `make_sweep.py` |
| `cluster/sbatch_bilevel.sh` | Bilevel CNN poison (`experiments/bilevel_cnn.py`), its victim, and its evaluation | Steps 1–2 |
| `cluster/sbatch_seeds.sh` | Five-seed CNN comparison, 19 array tasks (`--array=0-18%8`) | Poison files from the section above and `sbatch_bilevel.sh` |

Run the clean-pair scripts first, then the sweep:

```bash
python src/make_sweep.py          # writes attacks/grid_{mf,cnn,gbdt}.txt and prints the sbatch commands
sbatch cluster/sbatch_cnn.sh      # likewise sbatch_mf.sh, sbatch_gbdt.sh
# then run the three commands make_sweep.py printed, for example:
sbatch -J attack_cnn --time=01:00:00 --array=0-N%2 --export=ALL,FAMILY=cnn cluster/sbatch_attacks.sh
```

`sbatch_attacks.sh` skips grid lines whose results already exist, so rerunning the same command after a
cancelled or failed job continues where it stopped. Once the sweep finishes, run the detectors and
consolidation from the Pipeline section. `sbatch_seeds.sh` and `sbatch_bilevel.sh` write to
`results_ablation/`, which `experiments/analysis_seeds.py` reads.

## Reproducing the reported results

- **Main sweep:** 14 targets at 1% (`results/<family>/`), and budget and stealth sweeps on the five
  pre-registered targets.
- **Five-seed comparison:** `results_ablation/` plus `results/cnn/` (raw JSON, tracked), summarised by
  `experiments/analysis_seeds.py`. The poison files it reads are listed above.
- **Mechanism checks:** `experiments/diagnose_heldout.py` and `experiments/diagnose_poison.py`.
- Clean victims are the reference for every effect: each effect is the poisoned target rate
  minus the clean victim with the same seed.

## License

MIT (see `LICENSE`).

## Limitations

- MIND-small only; MIND-large was out of scope for the time available.
- Checkpoints are selected by dev click AUC, which reuses the evaluation users; clean and
  poisoned victims can stop at different epochs.
- Seed-to-seed noise is about 1.5 points, comparable to the effects. Method comparisons are
  not resolvable at five seeds.
- Cross-family transfer was prepared but not run.
