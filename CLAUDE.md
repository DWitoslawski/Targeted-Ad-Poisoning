# CLAUDE.md

Project context for Claude Code sessions working on this repo. For the full
narrative (why decisions were made, what the literature says, open
questions), read `PROJECT_SUMMARY.md` first. This file is the terser,
operational companion to it.

## What this repo is

CS 789 (Private & Secure AI) course project: a poisoning-based defense
against ad/interest profiling, built on the MIND-small news dataset.
Threat model is **gray-box**: the attacker knows the victim's model
*family* (CNN / MF / GBDT) and has access to the same training data, but
not the victim's exact hyperparameters or seed. Cross-family transfer
(e.g. CNN-crafted poison attacking an MF victim) is **out of current
scope** — revisit only if time remains after the gray-box results land.

## Environment

- Conda env name: `poisoning` (Python 3.10).
- `torch==2.6.0+cu124` — confirmed working against the cluster's A40 GPUs
  (driver supports CUDA up to 12.8; 12.4 build is backward-compatible).
  If you see `AssertionError: Torch not compiled with CUDA enabled`, the
  env has a CPU-only torch build — reinstall per that driver version, not
  a GPU/scheduling problem.
- Slurm: GPU jobs go through `sbatch_cnn.sh` (CNN pair), `sbatch_mf.sh`
  (MF pair) and `sbatch_gbdt.sh` (GBDT pair). Partition is set to
  `gpuq-a40` — **confirm this is the exact partition name** on the
  cluster (`sinfo -p gpuq-a40 -N -l`) before assuming jobs are
  misbehaving; a job that silently disappears from `squeue` has usually
  already finished or crashed — check `sacct -j <jobid> -X` before
  assuming a queue/resource problem.
- **Before submitting any Slurm job, check which nodes are available and
  which GPUs on them are idle.** Run `sinfo -p gpuq-a40 -N -l` for node
  state, then `ssh <node> nvidia-smi` for per-GPU use. Nodes are shared
  with other users (e.g. gpu003 and gpu004 are often busy with other
  users' processes), so pin each job to an idle GPU with
  `CUDA_VISIBLE_DEVICES` in the sbatch script. Do not assume GPU 0 is free:
  on gpu004 it has been in use by another user's process.
- Data and artifacts live on a **shared server/filesystem** both teammates
  use — do not regenerate `processed/*.npy` independently on a laptop;
  Doc2Vec training has randomness, so a locally-regenerated embedding
  table will not match the one the reported results were produced with.
  **TODO: pin the exact shared path as the default `--out_dir`/`--data_dir`
  in all scripts once confirmed** — currently defaults are relative
  (`processed/`, `.` for raw MIND folders).

## Data

MIND-small, downloaded via a **Hugging Face mirror**
(msnews.github.io denies direct access — do not spend time retrying it).
Raw layout expected by the scripts:
```
<data_dir>/MINDsmall_train/{news.tsv, behaviors.tsv}
<data_dir>/MINDsmall_dev/{news.tsv, behaviors.tsv}
```
`entity_embedding.vec` / `relation_embedding.vec` exist in the mirror but
are unused by the current pipeline.

### Planned: scale up to full MIND ("MINDlarge")

**Decision:** develop and debug on MIND-small (current state), then move
to the full MIND dataset or a large user subsample of it once the
pipeline is confirmed working. **Not done yet** — all current results are
MIND-small only.

**Framing:** MIND-small is a **proof of concept**. The headline results
are meant to come from MIND-large, whose user distribution is expected to
be different and more robust. Any design choice that depends on the data
(target categories, eligibility thresholds, budgets, feature ranges) must
be re-derived from MIND-large statistics, not copied from MIND-small.
Don't hardcode MIND-small-specific numbers.

**Target categories (decided):** the attack is run against **all eligible
categories**, not a single fixed target. Report the mean across targets,
with the spread. "Eligible" means:
- every category in `category_vocab.json` except the `other` bucket;
- with at least a minimum number of dev users who click that category.
  **Minimum: 1,000 dev users** (decided). Reasoning: it is about 0.4% of
  the 255,990 MIND-large dev users, large enough that the per-target success
  rate is not dominated by a handful of users, and it is well below the
  smallest real category (weather, 8,554), so all 14 categories stay
  eligible. This value was chosen from the MIND-large dev counts below and
  must be re-derived if the dataset changes.

**Reduced target set for the repeat-run and stealth analysis (pre-registered,
decided before any sweep results were seen):** the full 14-target run at 1%
budget and p5 is the complete reference. The follow-up analysis (budgets
0.25%–2%, p1 and p5 stealth, repeat seeds) uses five targets chosen by
category size, not by attack outcome: **sports** (largest), **foodanddrink**
(mid-large), **finance** (mid), **travel** (small), **weather** (smallest).
The choice must not be revised after seeing results. Report the 14-target
run in full as the main result, and the 5-target analysis as the secondary,
denser grid.

**MIND-large dev category counts** (`data/MINDlarge_dev`: 376,471
impressions, 255,990 unique users; 14 categories have at least one clicking
user; no `other` bucket in raw dev data):

| Category | Dev users clicking | Clicks |
|---|---|---|
| sports | 96,927 | 133,456 |
| news | 94,536 | 133,378 |
| lifestyle | 77,353 | 97,119 |
| foodanddrink | 29,529 | 34,821 |
| tv | 25,874 | 28,678 |
| health | 20,158 | 23,127 |
| finance | 18,728 | 21,099 |
| music | 18,303 | 19,440 |
| movies | 16,417 | 17,806 |
| entertainment | 13,542 | 14,730 |
| video | 12,864 | 14,414 |
| autos | 12,854 | 14,599 |
| travel | 12,294 | 13,370 |
| weather | 8,554 | 8,808 |

Every category has at least 8,554 dev users, so any minimum up to that
keeps all 14. The MIND-large `other` bucket will come from the train split
when `category_vocab.json` is rebuilt for MIND-large.

Full MIND has ~1,000,000 users / 161,013 news articles / 24.2M clicks,
versus MIND-small's 50,000 users / 94,057 users-with-activity / 65,238
articles / 347,727 clicks (~10x users, ~70x click volume). As with
MIND-small, MINDlarge's true held-out test set has no public labels —
`MINDlarge_dev` is the real evaluation set.

**All three scripts now take the split folder name as a flag, not a
hardcoded string** — switching datasets is a flag change:

```bash
python prep_news.py --data_dir . --out_dir processed \
    --train_name MINDlarge_train --dev_name MINDlarge_dev

python build_samples.py --data_dir . --out_dir processed \
    --train_name MINDlarge_train --dev_name MINDlarge_dev

python train_cnn.py --out_dir processed \
    --train_split MINDlarge_train --dev_split MINDlarge_dev
```

`build_samples.py` prefixes every output file with the split name, so
MIND-small and MINDlarge artifacts can coexist in the same `processed/`
directory without overwriting each other.

Before running the full MINDlarge: bump `--mem` in `sbatch_cnn.sh`
(currently `32G`, sized for MIND-small) — training-sample arrays scale
with impression count (~14x). If full MINDlarge proves too slow or
memory-heavy, fall back to a large user subsample of it rather than
reworking the pipeline — same file format, just fewer users.

## Pipeline and how to run it

Run in this order from the directory containing `MINDsmall_train/` and
`MINDsmall_dev/`:

```bash
# 1. Sanity-check the raw files (read-only, safe to rerun anytime)
python inspect_mind.py <data_dir>

# 2. Build Doc2Vec news embeddings + category labels
python prep_news.py --data_dir . --out_dir processed

# 3. Turn behaviors.tsv into fixed-size training/eval arrays
python build_samples.py --data_dir . --out_dir processed

# 4. Quick CPU sanity check before using a GPU allocation
python train_cnn.py --out_dir processed --epochs 1 --batch_size 512 --device cpu

# 5. Real training run (submit, don't run interactively)
sbatch sbatch_cnn.sh
```

`train_cnn.py` does **not** generate `processed/*` itself — it only loads what
steps 2–3 produced. If those files don't exist yet, it fails on `np.load`
with a file-not-found error, not a helpful message.

All three commands above default to the MIND-small folder names
(`MINDsmall_train`/`MINDsmall_dev`). To point at MINDlarge instead, add
`--train_name`/`--dev_name` (steps 2–3) or `--train_split`/`--dev_split`
(step 4) — see "Planned: scale up to full MIND" above.

### Key files

| File | Purpose |
|---|---|
| `inspect_mind.py` | read-only inspector for a MIND download; prints the stats the pipeline design depends on |
| `prep_news.py` | Doc2Vec training (train-titles only) + category vocab; writes `news_embeddings.npy`, `news_category.npy`, `news_id2idx.json`, `category_vocab.json`, `doc2vec.model` |
| `build_samples.py` | behaviors.tsv → fixed-size arrays; negative sampling (4:1) on **train only**, full candidate list kept on **dev** |
| `models/cnn.py` | `CNNSurrogate` — Conv1d over the history *sequence* (each article is one Doc2Vec vector, not a word sequence); two heads: click (dot product) + interest (classifier) |
| `train_cnn.py` | training loop; per-impression AUC (not raw accuracy — click rate is ~4%, accuracy is meaningless here); best-checkpoint tracking + early stopping |
| `sbatch_cnn.sh` | slurm submission script, A40 partition |
| `train_mf.py`, `models/mf.py` | MF profiler (mean of learned item embeddings → click + interest heads) and its trainer |
| `features.py`, `train_gbdt.py` | hand-built profile features; XGBoost click + interest models (CUDA on the cluster) |
| `sbatch_mf.sh`, `sbatch_gbdt.sh` | slurm scripts for the MF and GBDT pairs |
| `attack.py` | poison generator for gray-box attacks: `--attacker mf/cnn/gbdt` gradient guidance from the same family, `--strategy random` baseline; stealth-checked fakes; writes `data/processed/poison/*.npz` |
| `attack_cnn.py` | CNN guidance: gradient-times-input saliency on probe histories |
| `attack_gbdt.py` | GBDT guidance: query-based greedy search on the attacker's interest model under stealth bounds |
| `eval_transfer.py` | victim evaluation: target rate and mean target probability on real dev users |
| `make_grid.py` | builds the attack grid (`attacks/grid_<family>.txt`) and estimates GPU time |
| `run_attack_task.sh`, `sbatch_attacks.sh` | one grid line = poison → victim → eval; run as a Slurm array (`--gres=gpu:1`). `REP=r` runs repeat r (victim seed 1+r, poison seed r, `_r<r>` suffix) |
| `docs/presentation_outline.md`, `docs/build_deck.py` | the presentation outline is the source; `build_deck.py` generates the git-ignored `docs/presentation.pptx` (29 slides) from it and the figures. Edit the outline, then rebuild; do not hand-edit the deck |
| `make_feedback_figures.py` | figures from real data for the presentation (seed strip, clean noise, 14-target box, collateral, stealth scores). Replaces the placeholder `make_arm_comparison_fig.py` |
| `detect.py` | stealth detectors (CPU): Isolation Forest fit on real users, and 5-fold logistic regression; reports fake flag rate at 1% real false-positive rate |
| `make_sweep.py` | writes the phased sweep grids (`attacks/grid_<family>.txt`, 6 columns incl. repeat) and prints the sbatch commands |
| `aggregate.py` | results JSON → `results/tables/*.csv` (main table, budget × stealth, detection trade-off) and plots |
| `run_detect_all.py` | runs `detect.py` over every poison file that has no detector result yet |
| `diagnose_poison.py`, `diagnose_heldout.py` | mechanism checks: training signal, fake users' own P(target), held-out fakes, distinct pool articles |
| `sbatch_popular_test.sh` | the popular-aligned pool test (MF, sports and weather, 2%); results in `results_ablation/`, kept out of the main tables |
| `attack.py --pool_mode popular_aligned` | option added for the pool test; default (`score`) is unchanged |
| `attack_loss.py`, `sbatch_loss_poc.sh`, `sbatch_loss_poc_cnn.sh` | loss-aligned pool scores (MF and CNN) and the PoC victim jobs; `attack.py --pool_mode loss_aligned` |
| `requirements.txt` | `torch`, `gensim`, `pandas`, `numpy`, `scikit-learn` |

### Stealth constraint (decided)

Fake users are accepted only if all four profile features fall inside the
real users' percentile range, using **rejection sampling**:
history length, category entropy, repeat-click rate, and target share.
The range is `[stealth_pct, 100 - stealth_pct]` over real train users, with
`stealth_pct` default **5** (p5–p95). A candidate that fails any feature is
resampled, up to `--max_tries` (default 200). Fakes that never pass are
dropped and counted, so the acceptance rate is always reported.

- The feature definitions must match `features.py`, since the same features
  will feed the Isolation Forest stealth detector.
- Target share is drawn from real users who have any target-category clicks,
  so fakes resemble target-interested real users.
- **Stealth is a sweep, not a fixed setting.** Report attack success against
  detector flag rate across `stealth_pct` values (for example 1, 5, 10).
  The MIND-small smoke test showed the trade-off: at p5, acceptance is 54% and
  the mean target share of fakes is 0.16. At p1, acceptance is 92% and the mean
  target share is 0.18. Looser checks give stronger but more detectable poison.
- The range is computed from the dataset in use. For MIND-large, re-derive
  the percentiles from MIND-large train, not MIND-small.

### Current best checkpoint

The original reference CNN is archived as
`models/archive/surrogate_cnn_original.pt` — embeddings unfrozen,
early-stopped at epoch 3, **dev_AUC = 0.6347, dev_interest_acc ≈ 0.2945**.
It's the reference result cited in the written report; don't overwrite it.

Current gray-box pairs are named by family and role in `models/`:
`cnn_attacker.pt` / `cnn_victim.pt`, `mf_attacker.pt` / `mf_victim.pt`,
`gbdt_attacker_*.json` / `gbdt_victim_*.json` (click and interest models plus
`_meta.json`). The attack baseline is the attacker model of each family.

## Known gotchas (already fixed in the current scripts — don't reintroduce)

- `num_workers` in the `DataLoader`s defaults to **0**. The dataset is
  loaded fully into memory in `MindDataset.__init__`, so worker processes
  add multiprocessing overhead without speeding anything up, and have
  caused "too many open files" crashes on this cluster before.
- `--freeze_embeddings` uses `argparse.BooleanOptionalAction` so
  `--no-freeze_embeddings` actually works. Plain `action="store_true"`
  with `default=True` cannot express "off" from the CLI — don't revert
  this.
- `train_cnn.py` saves the **best** checkpoint by dev AUC, not the final
  epoch's. With embeddings unfrozen, the model overfits after a few
  epochs (train loss keeps dropping, dev AUC turns over and falls) —
  early stopping (`--patience`, default 5) exists specifically to catch
  this. If you change the training loop, keep this behavior.
- Interest-head labels are `-100` for unclicked (negative) candidates —
  this is a `CrossEntropyLoss(ignore_index=-100)` convention, not a typo.
  We don't supervise the interest head on negatives because we don't
  actually know if an unclicked article is off-interest or just lost to a
  better option.

## Not built yet (next work)

1. **Attack success metric is undecided** — accuracy-drop on real users vs.
   targeted misclassification toward one attacker-chosen category. This
   changes the loss function in the filler-selection step. Check
   `PROJECT_SUMMARY.md` §9.1 before writing attack code; don't assume one.
2. **Gray-box pairs are built for CNN, MF and GBDT** (`train_cnn.py`,
   `train_mf.py`, `train_gbdt.py`). MF uses the CNN's two-head pattern
   (user vector = mean of learned item embeddings → CTR dot product +
   interest classifier). GBDT uses **two independent XGBoost models**
   (click, interest) on hand-built features from `features.py`, with
   early stopping on a train holdout (dev is never used for stopping).
3. **Poisoning attack: built, sweep running (MIND-small).** `attack.py
   --attacker {mf,cnn,gbdt}` generates gray-box poison from the attacker of the
   same family:
   - MF: linear guidance (`w_t · e_a`, top-50 pool).
   - CNN: gradient-times-input saliency on probe histories (`attack_cnn.py`).
   - GBDT: query-based greedy refinement against the attacker's interest model,
     accepting only stealth-valid moves (`attack_gbdt.py`).
   - `--strategy random` is the model-free baseline, shared across families.
   - `--pool_mode popular_aligned` (test only so far): restricts the pool to
     target articles at or above the median train click count. See the open
     issue below: the median filter did not change the pool.

   Every trainer takes `--poison` (appends rows to training only; dev is never
   poisoned), and `eval_transfer.py` measures the victim's target rate on real
   dev users. The sweep is driven by `make_sweep.py` (phases A/B/C, see
   Phase layout below) and `run_attack_task.sh` (one grid line = poison →
   victim → eval, skip-if-done), submitted as Slurm arrays with two lines per
   GPU (`sbatch_attacks.sh`).

   **Open issue: the gradient pool is too narrow for real users.** The 50
   top-scored target articles appear in only 1 of 73,152 MIND-small dev
   histories. The poisoned victim learns them (P(sports) on held-out fakes
   rises from 0.21 to 0.68) but the effect does not reach real users. Options
   under consideration: a stronger popularity filter (for example the top
   quartile of train click counts), or a larger pool. Any change means
   rerunning the gradient arm.

4. **Stealth detector: built** (`detect.py`, CPU). Isolation Forest fit on real
   users (1% false-positive rate) and a 5-fold logistic regression. First
   result on the MF gradient poison at 1%, p5: IF flags 0 of 500 fakes;
   supervised AUC 0.70, flags 2.4% of fakes at 1% FPR. `run_detect_all.py`
   runs it over every poison file; results go to `results/detect/`.

## Proof of concept: loss-aligned poisoning (2026-11-28, not part of the frozen sweep)

Added after the design freeze, as preliminary work for future work. It is a
single configuration (sports, 2%, p5), not a sweep arm.

- **Idea:** score each target article by its first-order effect on the REAL
  users' target loss, instead of the proxy (MF: `E[a]·w_t`; CNN: saliency on the
  probe history). Score = `<dL_real/dE[a], dℓ_fake/de_a>`, where ℓ_fake = CE(target)
  at a probe slot.
- **Code:** `attack_loss.py` (MF: `loss_aligned_scores`; CNN: `cnn_loss_aligned_G`
  and `cnn_loss_aligned_probe`), wired into `attack.py` as `--pool_mode loss_aligned`.
  Default `--pool_mode score` is unchanged.
- **Mechanism check (pool overlap with real dev histories, sports 2%):**
  - MF: proxy 0.0014% of dev users; loss-aligned 7.5%.
  - CNN: proxy 0.79%; loss-aligned 7.5%.
- **Victims:** MF and CNN victims with the loss-aligned poison, trained with the
  sweep configs and evaluated against the same-family 2% proxy and random results.
  Results go to `results_ablation/` (not in the main tables).
  Scripts: `sbatch_loss_poc.sh` (MF), `sbatch_loss_poc_cnn.sh` (CNN).
- **Claim scope:** report as preliminary evidence on one configuration. Do not
  claim superiority in general.

## Phase layout of the sweep (`make_sweep.py`)

- **A:** all 14 eligible targets, 1%, p5, repeat 0, all three families.
- **B:** MF only, 5 pre-registered targets, budgets 0.25/0.5/2%, p5, repeat 0.
- **C:** CNN and GBDT only, 5 pre-registered targets, all four budgets, p1 and
  p5, repeats 0–2.
- Clean victims: one per family per repeat.

## Results so far (MIND-small, as of 2026-11-28; sweep still running)

- **Effect rises with budget** for all families. Gradient arm: 0.3–0.7 points at
  0.25%, 1.3–1.5 at 2%. Random arm: 0.1–0.8 at 0.25%, 0.9–2.1 at 2% (GBDT highest). Effect = poisoned target rate
  minus the matched clean victim's rate.
- **Gradient guidance does not beat random**: MF, CNN and GBDT are within noise
  of each other at 1% and 2%; GBDT random is higher at 2% (0.021 vs 0.013).
- **Stealth (p1 vs p5)** makes little difference to the target rate.
- **Collateral:** GBDT click AUC drops by about 0.005–0.007; CNN and MF are
  close to zero.
- **Mechanism (MF, sports, 1%, gradient):** the poison adds 2,500 target
  clicks (about 9% more target positives). Fake users' own P(target) rises
  from 0.18 to 0.94, real dev users move by +0.001 (mean P(target)). Held-out
  fakes rise from 0.21 to 0.68, so the victim generalizes within the attack
  distribution. The gap is the narrow pool (see open issue).
- **Detection:** Isolation Forest flags almost nothing at p5; the supervised
  detector catches a small fraction. Full trade-off table pending.

## Final state of the study (2026-11-28)

- **Sweep:** complete for all three families (MF 59 lines, CNN 261, GBDT 261;
  one GBDT repeat line re-run as job 136284). Results in `results/`.
- **Main effect (14 targets, 1%, p5, repeat 0):** small, roughly 0.5 to 0.8 points
  on average across families. Gradient guidance does not beat random filler.
- **Budget effect:** gradient arm 0.3–0.7 points at 0.25%, 1.3–1.5 at 2%; random arm 0.1–0.8 and 0.9–2.1.
- **Collateral:** GBDT click AUC drops by about 0.005–0.007; CNN and MF stay near zero.
- **Detection:** Isolation Forest flags almost no fakes at p5; the supervised
  detector flags a small share at 1% FPR. Trade-off table in `results/tables/`.
- **Mechanism:** the proxy pool appears in 0.0014% of real dev histories (MF) and
  0.79% (CNN). The victim learns the pool on held-out fake-like histories but the
  effect does not reach real users.
- **Loss-aligned proof of concept (sports, 2%, p5, one seed):**
  - Pool overlap: 7.5% of real dev histories (MF and CNN), against the proxy's
    0.0014% (MF) and 0.79% (CNN).
  - Full retraining, MF: effect +0.012 (loss-aligned), +0.012 (proxy), +0.014 (random).
    No difference.
  - Full retraining, CNN: effect +0.038 (loss-aligned), +0.034 (proxy). Within seed noise.
  - Continuation test (fine-tune the attacker with clean data mixed in, 50 steps):
    dev target rate 0.350 (loss-aligned, 50-article pool), 0.378 (200), 0.364 (500),
    0.295 (proxy), 0.115 (clean only). Not equivalent to retraining; shows a larger
    gap than full retraining does.
- **Cross-family extension:** NOT run. Scoped version (6 victims, sports, 2%, gradient
  poison) was prepared (`sbatch_crossfam.sh`) and cancelled before it started,
  pending the poison-type decision. Recommended: proxy poison, since full MF
  retraining shows no advantage for loss-aligned selection.

## Final results (2026-11-29, five matched seeds; tables in results/analysis/)

Sports, CNN, 2% budget, p5. Effect = poisoned target rate minus the clean victim with the same seed.

| Arm | Mean effect | SD across seeds |
|---|---|---|
| Proxy (gradient-guided) | +0.015 | 0.026 |
| Random filler | +0.014 | 0.023 |
| Loss-aligned | +0.019 | 0.022 |
| Bilevel (unrolled) | -0.001 | 0.016 |
| Controlled dose, 5 positives | +0.015 | 0.025 |
| Controlled dose, 10 positives | +0.017 | 0.019 |
| Controlled dose, 20 positives | +0.008 | 0.009 |

- **Dose result revised:** with three seeds the effect appeared to fall with more positives; with five it does not. Target-label volume is not established as the driver.
- **No method is separable** from the others at this sample size. Bilevel shows no effect.
- **Clean victims vary by about 1.5 points across seeds**, so the seed noise is as large as the effects. Seed 5 is negative for every arm, which suggests an unusually high seed-5 clean victim.
- **Fixed-epoch check (10 epochs, final model):** clean rates range from 0.126 to 0.161 across seeds; the proxy effect is +0.013 on average with the same kind of spread. The check cannot settle the early-stopping question.
- **Weather (2%, p5, seeds 1-3):** loss-aligned +0.004 (SD 0.001), proxy +0.004 (SD 0.0005), random +0.004 (SD 0.001). Consistent but small; the weather base rate is low.

## Known limitations (to report)

- **Checkpoint selection:** every neural victim, and the attacker, keeps the epoch
  with the best dev click AUC. That reuses the dev users used for the target-rate
  metric, and clean and poisoned victims may stop at different epochs (for example
  MF clean reached the 50-epoch cap while poisoned victims stopped at 44–48; CNN
  stopped at 4 vs 5). Expected effect on the comparison is small, but not measured.
- **Architecture bias:** the loss-aligned score is computed on the attacker's own
  weights, so the fine-tune test is in-sample for the attacker. Whether the gap
  transfers to a different architecture or seed is untested.
- **Single seed** for the loss-aligned and proxy victims at one configuration.
- **MIND-small only.** MIND-large out of scope for time.

## Future work (recommended, not run)

1. Select checkpoints on a held-out train split using the interest cross-entropy on
   clicked rows (not dev click AUC, not the target rate). GBDT already uses a train
   holdout; the neural models would need retraining.
2. Fixed-epoch comparison of clean and poisoned victims, as a robustness check.
3. Loss-aligned selection over several targets and seeds; larger pools (the
   continuation test suggests coverage helps modestly, saturating near 200 articles).
4. Architecture-transfer test for the loss-aligned poison (same architecture, new
   seed; then a different architecture).
5. Cross-family transfer (the scoped version is in `sbatch_crossfam.sh`).

## Decisions made (2026-11-28)

- The repeat-seed and p1 cuts for the gradient arm are **conditional** on the
  popular-aligned pool showing a clear gain. Not yet decided.
- MF victims stay at **50 epochs**. Capping MF epochs would require rerunning
  every MF victim (including random and clean), so it saves little.
- Victim checkpoints are kept for now; the disk quota was raised to 100 GB.
- The loss-aligned PoC is run as preliminary work, time-boxed, for one target and one budget.
- Time estimate (2026-11-28): sweep remaining ~77 CNN victims, 1 GBDT, about 3–4 hours
  on the free GPUs; MF PoC victim ~2 hours; CNN PoC victim 15–30 minutes once a GPU frees.

## Reference docs

- `PROJECT_SUMMARY.md` — full narrative: why MIND, why gray-box, why this
  architecture, literature comparisons, bug history.
- `Resources.xlsx` — publications tracker (reviewed / to-read / removed,
  with notes on relevance to this specific project). The duplicate GP
  entry has been merged and DPA2DL's venue filled in (see
  `PROJECT_SUMMARY.md` §7 for what was fixed). **Still open:** the
  Datasets tab lists HarmBench and BUSI, which are out of this project's
  scope (same reason the LLM-safety papers were removed) but haven't been
  explicitly dropped — flag before assuming they're relevant.
- `CS789Proposal.pptx` — original course project proposal.

## Presentation figures and corrections (2026-11-29)

- **Per-arm budget ranges** replace the earlier combined ranges (see the gradient and random
  numbers above). Presentation slide 14 uses the gradient arm.
- **News outlier:** for CNN, news as the target gives effects near -6 points on the argmax target
  rate. News is the majority class (about 71% of clean users predicted news), so the metric
  saturates. The CNN 14-target mean is pulled down by it; medians (1.0 points for CNN gradient) are
  the better summary. Full table in `results/analysis/target_summary_1pct.csv`.
- **Clean-victim noise:** SD of about 1.5 points across seeds for CNN (range 3.5). MF has one
  logged clean seed; GBDT has three.
- **Stealth:** Isolation Forest flags 0% of proxy fakes at 1% real FPR (re-verified).
- **Figures** in `results/analysis/figures/`; generated by `make_feedback_figures.py` (real data
  only; the uploaded `make_arm_comparison_fig.py` used synthesized points and was not used).
- **Deck:** `docs/presentation_outline.md` (29 slides; main body about 17.7 min) is the source
  for `docs/build_deck.py`, which writes `docs/presentation.pptx` (git-ignored).
