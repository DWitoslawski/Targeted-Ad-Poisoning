# Project Summary — Poisoning the Profile (CS 789)

**Course:** CS 789 — Private & Secure AI
**Team:** Daniel Witoslawski & Ian Wakayu
**Key dates:** presentations begin Nov 30; final report/write-up due the week of Dec 9.
**Repo reference docs:** `CS789Proposal.pptx` (original proposal), `Resources.xlsx`
(publications/dataset tracker) — both committed to the project repository.

## 1. What this project is

A user-side poisoning defense against ad/interest profiling. The attacker (the
"defender," from the user's point of view) injects a small, bounded number of
crafted fake interactions into their own click history so that a profiler
trained on that data infers the wrong interests. We measure:

- **Effectiveness** — how much the profiler's interest inference degrades
  (or is pushed toward a chosen wrong category).
- **Stealth** — whether the injected history looks anomalous to a detector.
- **Transfer** — whether poison crafted against one surrogate model still
  works against a different model of the same general type (**gray-box**
  setting — see Section 3).

This is adapted from the HARPO line of work (surrogate profiler + optimized
poison, compared against a random-noise baseline like TrackMeNot) but built
on a dataset and model stack chosen to fit a ~3-week implementation window.

## 2. Dataset: MIND-small → full MIND (planned)

**Decision:** develop and debug the full pipeline on MIND-small (cheap,
fast iteration), then scale up to the full MIND dataset ("MINDlarge") or a
large subset of it once the pipeline is working end to end. This is not
yet done — all current results (Section 5) are MIND-small only.

**Scale comparison** (verified via search, not memory): MIND-small samples
50,000 users from the full dataset and has 94,057 users / 65,238 news
articles / 347,727 clicks. The full MIND has 1,000,000 users / 161,013
news articles / 24,155,470 clicks — roughly 10x the users and 70x the
click volume. Measured on our own MINDlarge download (`data/MINDlarge_train`
and `data/MINDlarge_dev`), the split statistics are:

- **MINDlarge_train:** 2,232,748 impressions, 711,222 unique users, 101,527
  articles, 18 categories; Nov 9–14, 2019; 4.05% click rate.
- **MINDlarge_dev:** 376,471 impressions, 255,990 unique users, 72,023
  articles, 17 categories; Nov 15, 2019; 4.08% click rate.
- **Overlap:** 84.7% of dev users (216,778 of 255,990) also appear in train;
  39,212 dev users are unseen in train.

These replace the earlier figures from a reproduction paper (698,365 train
users, 2,186,683 train impressions, 196,444 dev users, 365,201 dev
impressions), which did not match this download. As with MIND-small, **MINDlarge's true held-out test set
has no public labels** (reserved for the leaderboard) — MINDlarge_dev is
the real evaluation set, just much bigger.

**Practical implications not yet addressed:**
- Doc2Vec training time scales with corpus size (~3x more articles).
- Negative-sampled training arrays scale with impression count (~14x) —
  still likely fits in memory on the A40 node, but `sbatch_train.sh`'s
  `--mem=32G` should probably be increased before a full MINDlarge run.
- If full MINDlarge proves too slow/memory-heavy, fall back to a large
  user subsample of MINDlarge (same file format, smaller scale) rather
  than reworking the pipeline.

**Done to enable this:** `prep_news.py`, `build_samples.py`, and
`train.py` no longer hardcode `MINDsmall_train`/`MINDsmall_dev` — all
three now take `--train_name`/`--dev_name` (or `--train_split`/
`--dev_split` in `train.py`) so switching datasets is a flag change, not a
rewrite. See `CLAUDE.md` for the exact flags. Verified end-to-end against
synthetic data under `MINDlarge_train`/`MINDlarge_dev`-style folder
names — small and large runs can coexist in the same `processed/`
directory, since the split name is now baked into each output filename.

### MIND-small — current statistics (what all results below are based on)

- Source: originally tried msnews.github.io, which **denies direct
  download**. Working download is a **Hugging Face mirror** (confirmed
  working).
- Files in use: `news.tsv`, `behaviors.tsv` (both train and dev splits).
  `entity_embedding.vec` / `relation_embedding.vec` exist in the mirror but
  are **not used** in the current pipeline.
- Train split: Nov 10–11, 2019. Dev split: Nov 15, 2019 (temporal split).
  MIND-small has **no separate labeled test set** — dev is standing in for
  both validation and final reporting. This is a known limitation to
  mention in the write-up.
- Key stats (from `inspect_mind.py`, run against the real mirror data):
  - ~51K unique articles in train, ~42K in dev.
  - 17 categories; several are extremely rare (e.g. `kids`, `middleeast`,
    `games`, `northamerica`) and get bucketed into an `"other"` class
    during preprocessing (threshold: <20 train examples).
  - History length: median 19, p90 78, max in the hundreds.
  - Click rate ~4% of all impression candidates — this is why negative
    sampling is necessary for training (see Section 5).
  - 100% of history/candidate NewsIDs referenced in `behaviors.tsv` are
    found in `news.tsv` (no ID-mismatch problem).

## 3. Threat model (decided)

- **Gray-box:** the attacker knows the *type* of model the victim uses
  (e.g. "it's a CNN-based profiler") and has access to the same
  public training data, but does not know the victim's exact
  hyperparameters, random seed, or train/val split.
- **Cross-family transfer is deferred.** The original plan considered one
  CNN surrogate attacking MF and GBDT victims directly (which would mostly
  be a *black-box*, not gray-box, test). Current scope: build a proper
  gray-box pair (attacker + victim, same architecture family, different
  config) **within each family** first. Cross-family transfer is a
  "come back to it if time allows" stretch goal, not committed scope.

## 4. Surrogate family and profiler design (decided)

Three model families, each needing its own gray-box attacker/victim pair:

1. **CNN** (built first, see Section 5) — Doc2Vec title embeddings +
   Conv1d over the user's click-history sequence.
2. **MF** (not yet built) — matrix-factorization-style user/item latent
   vectors; can reuse the CNN's two-head pattern (dot-product CTR head +
   small classifier interest head on the user vector).
3. **GBDT** (not yet built) — gradient-boosted trees on hand-built profile
   features. No shared embedding to hang two heads off of, so this will be
   **two independent models** (one for click, one for interest) rather
   than one model with two heads.

**Two-head design (agreed):** every profiler should predict both
- a **CTR / click head** (will this user click this candidate article?), and
- an **interest head** (what category does this user care about, inferred
  from their click history?).

Interest head is only supervised using the **category of clicked
candidates** — negative (unclicked) candidates get an ignored label
(`-100`), since we don't actually know if a shown-but-unclicked article is
off-interest or just lost to a better option.

## 5. CNN surrogate — built, trained, and working

**Pipeline (all scripts tested, see `CLAUDE.md` for file list and how to run):**

1. `inspect_mind.py` — read-only inspector; confirms file layout, label
   presence, category distribution, history-length percentiles, etc.
   Already run successfully against the real mirror data.
2. `prep_news.py` — trains a Doc2Vec model on **train-only** titles (dev
   vocabulary is never leaked into training), infers vectors for dev-only
   articles, and builds the category vocabulary (rare categories →
   `"other"`). Outputs the embedding table, category labels, and ID
   mappings.
3. `build_samples.py` — turns `behaviors.tsv` into fixed-size arrays:
   history indices (padded/truncated to `HIST_LEN=50`, keeping the most
   recent clicks), candidate index, click label, interest label (masked
   for negatives), and impression group ID (needed for per-impression AUC).
   **Negative sampling (4 negatives per positive) is applied to train
   only** — dev keeps every candidate, because per-impression AUC/nDCG
   need the full, real candidate list to mean anything.
4. `model.py` — `CNNSurrogate`: a shared news-embedding table (optionally
   frozen), a Conv1d run across the *history sequence* (not across words —
   each article is already collapsed to one Doc2Vec vector), masked
   max-pooling to get a user vector, then two heads (click dot-product,
   interest classifier).
5. `train.py` — training loop with:
   - AUC computed **per impression and averaged** (the standard MIND
     ranking metric), not raw accuracy (which is misleading given the 4%
     click rate).
   - Best-checkpoint tracking by dev AUC + early stopping (patience=5) —
     this was a real bug fix (see Section 6).
   - `--no-freeze_embeddings` flag to allow fine-tuning the Doc2Vec vectors
     jointly with the rest of the model (also a real bug fix).

**Final result (current working baseline):**

- Frozen-embeddings run: plateaued at **dev_AUC ≈ 0.56–0.58** after ~3–4
  epochs — diagnosed as a capacity bottleneck (Doc2Vec vectors trained
  unsupervised on titles, never adapted for click prediction).
- Unfrozen-embeddings run (current best): peaked at **epoch 3**,
  **dev_AUC = 0.6347**, **dev_interest_acc ≈ 0.2945**, then overfit
  (train loss kept falling, dev AUC kept falling too) until early stopping
  triggered at epoch 8.
- **Checkpoint saved: `surrogate_cnn.pt`** — this is the current frozen
  baseline the poisoning attack should target.

**How this compares to the literature (verified via search, not memory):**
- MIND's official leaderboard (0.73–0.75 AUC) is from heavily engineered
  ensembles (multiple architectures, pretrained LMs, extra feature
  channels) on MINDlarge's hidden test set — **not a fair comparison
  point** for a single lightweight surrogate.
- Published single-model baselines (NAML, NRMS, LSTUR) on MIND-small land
  around **0.65–0.68 AUC** across several sources. Our simpler Doc2Vec+CNN
  surrogate at 0.6347 is reasonably close given it has none of their
  attention mechanisms or multi-view news encoders — judged **good enough
  to proceed to the attack phase**, not worth further tuning right now.

## 6. Bugs found and fixed along the way

- **`DataLoader` "too many open files"** — caused by `num_workers=2`
  spawning worker processes unnecessarily for an already-in-memory
  dataset. Fixed: default `num_workers=0`, exposed as a flag.
- **`torch.cuda.is_available()` was `False` on the GPU node** — the conda
  env had a CPU-only torch build. Fixed by reinstalling
  `torch==2.6.0+cu124` (matches the cluster's driver, CUDA 12.8,
  backward-compatible).
- **`--freeze_embeddings` couldn't actually be turned off** — it was
  `action="store_true", default=True"`, which can't express "False" from
  the CLI. Fixed with `argparse.BooleanOptionalAction`
  (`--no-freeze_embeddings` now works).
- **Checkpoint was saving the *last* epoch, not the *best* one** — directly
  caused the overfitting run to save its worst state. Fixed: track best
  dev AUC, save that state dict, early-stop on patience.

## 7. Publications tracker status

Maintained in `Resources.xlsx` in the repo root (not a code artifact, kept
separately). Current state:
- **Reviewed:** HARPO, 2024 poisoning survey (2401.01527), TrackMeNot,
  Sharpness-Aware, DPSBA (NeurIPS 2025), Gradient Passing / GP (RecSys
  2024), DPA2DL (NDSS 2021).
- **To read, priority order:** DPA2DL *(now reviewed — update tracker)*,
  RAPU-R, PGA, AdNauseam (found: Howe & Nissenbaum, IWPE 2017), the second
  poisoning survey (2406.01022), Doc2Vec citation, MIND citation, BarsCTR.
- **Removed:** three LLM-safety papers (out of scope), the Robust
  Recommender System survey (redundant — two poisoning surveys cover
  defenses, which is sufficient for this project's scope).

**Cleanup done (this pass):** the repo's `Resources.xlsx` had a duplicate
GP entry with two different sets of notes (one from each teammate,
independently) — these have been merged into a single row combining both.
DPA2DL's missing venue field is now filled in (NDSS 2021). The five rows
that were reviewed but never marked in the Status column (HARPO, the 2024
poisoning survey, TrackMeNot, Sharpness-Aware, DPA2DL) are now correctly
marked "Reviewed." The Overview tab's paper-count formulas had also
reverted to an earlier buggy version that only counted rows 3–5
(undercounting once the tracker grew past 5 entries) — reapplied the fix
so they count by Status across the full range instead.

**Not touched, flagged for your attention:** the Datasets tab still lists
HarmBench and BUSI, which are unrelated to this project's ad-profiling
scope (same category as the LLM-safety papers that were already removed
from Publications). I didn't remove them since nobody has explicitly
scoped them out yet — worth a quick decision on whether to drop them too.

## 8. Infrastructure

- Training runs on a **slurm GPU cluster with A40 access**
  (`sbatch_train.sh`, partition `gpuq-a40` — confirm exact partition name
  on your cluster).
- Conda env: `poisoning`, Python 3.10, `torch==2.6.0+cu124`.
- **Both teammates work on a shared server/filesystem** for data and
  artifacts — no need to copy `processed/` or checkpoints between
  machines. **Open TODO:** the exact shared path has not yet been pinned
  down in the scripts (defaults are currently relative, e.g. `processed/`)
  — needs to be set as an explicit default once the path is known.

## 9. Open decisions before writing the attack

1. **Attack success metric** — not yet decided:
   - **Accuracy-drop framing**: poisoned retraining degrades the
     surrogate's interest-classification accuracy on real users
     (matches the original "poison the profile" framing).
   - **Targeted misclassification framing**: poisoned retraining pushes
     real users' inferred interest toward one attacker-chosen category
     (closer to DPA2DL's "promote item t" framing, adapted to interest
     rather than CTR).
   - These need different loss functions in the filler-selection step, so
     this needs to be settled before the attack script is written.
2. **Stealth detector** — planned: Isolation Forest (primary, unsupervised)
   on hand-built profile features (history length, category entropy,
   repeat-click rate, share of clicks in the target category), plus a
   supervised fake-user classifier as a stronger secondary check. This is a
   new feature set — **not directly comparable** to DPA2DL's rating-based
   SVM-TIA features, since MIND is implicit click data, not explicit
   ratings.
3. **Poison budget** — small by design: sweep 0.25%, 0.5%, 1%, 2% of users;
   treat the smallest budget that still moves the target metric as the
   headline result (following DPA2DL/GP conventions of averaging over many
   seeds/target sets given how noisy small-budget attacks are).
4. **Stealth constraint (decided):** fake users are accepted only if all four
   profile features (history length, category entropy, repeat-click rate,
   target share) fall inside the real users' p5–p95 range, enforced by
   rejection sampling. The range is a sweep parameter (p1 to p10 are the
   planned values), and attack success is reported against detector flag
   rate, since looser checks give stronger but more detectable poison. On
   MIND-small, p5 gives 54% acceptance and mean target share 0.16; p1 gives
   92% acceptance and mean target share 0.18.
5. **Target categories (decided):** all eligible categories, not a single
   target. Eligible means every category except `other` with at least 1,000
   dev users clicking it. On MIND-large dev, all 14 categories qualify
   (smallest is weather, 8,554 users). Results are reported as mean and spread
   across targets.
6. **Dataset:** MIND-small is the only dataset used. MIND-large was planned as the headline
   dataset but is out of scope for the time available (see Section 2 and Section 12). The MIND-large split is 711,222 train users and
   255,990 dev users, with 84.7% of dev users also in train.

## 10. Status and next steps (as of 2026-11-28)

**Time estimate:** the remaining sweep (~77 CNN victims, 1 GBDT) takes about
3–4 hours on the free GPUs. The MF PoC victim takes about 2 hours, and the
CNN PoC victim 15–30 minutes once a GPU frees. Aggregation and tables take
about 30 minutes after the sweep ends.


**Done**
1. Attack success metric: targeted misclassification toward one attacker-chosen
   category (Section 9.1).
2. Gray-box pairs for CNN, MF and GBDT trained on MIND-small (50-epoch cap for
   the neural models; early stopping on dev AUC for the neural models and on a
   train holdout for GBDT).
3. Poison generator for each family (`attack.py`), with a random baseline,
   stealth-checked fakes, and end-to-end verification (generate, train, evaluate).
4. Stealth detector (`detect.py`): Isolation Forest and supervised classifier.
5. The main sweep for all families, with the 14-target 1% run complete for MF
   and largely complete for CNN and GBDT. Budget and stealth sweep on the five
   pre-registered targets is running, along with repeat seeds for CNN and GBDT.

**Open issues**
- The gradient-guided pool (top 50 target articles) is too narrow for real
  users. It appears in 1 of 73,152 dev histories, so the poison's effect does not
  reach real users (Section 11).
- The popular-aligned pool test was invalid: a median popularity filter left the
  pool unchanged. It needs a stronger filter (for example the top quartile of
  train click counts) before it can answer the question.

**Pending decisions**
- Whether to rerun the gradient arm with a better pool, and if so, whether to
  drop repeat seeds and p1 for CNN and GBDT to save time. Estimated rerun cost:
  about 60 GPU-hours (MF 52, CNN 7, GBDT 1.5), down from about 91 without the cuts.
- MF victim epoch cap: kept at 50, since changing it would require rerunning all
  MF victims.

**Remaining**
- Finish the sweep, then run `run_detect_all.py` and `aggregate.py` for the
  final tables and plots.
- Write up the results, including the negative result on gradient guidance and
  the mechanism (Section 11).
- MIND-large is out of scope for the time available. Say so in the write-up.

## 11. Preliminary work: loss-aligned poisoning (proof of concept)

Added after the design freeze, as preliminary work for future work. One
configuration only: sports, 2% budget, p5 stealth.

- **Idea:** choose the poison pool by how each article's training effect moves
  the real users' target loss, rather than by the attacker's own weights. Score:
  `<dL_real/dE[a], dℓ_fake/de_a>`, first order.
- **Mechanism check:** the loss-aligned pool appears in 7.5% of real dev
  histories for both MF and CNN. The proxy pool appears in 0.0014% (MF) and
  0.79% (CNN). This is the mechanism the main study points to.
- **Result:** pending. MF and CNN victims are training; the comparison is against
  the proxy and random results at the same budget.
- **Claim scope:** this is a hypothesis test on one configuration, not a general
  claim that loss-based poisoning is superior.

## 11b. Results so far (MIND-small)

- **Effect vs budget:** the target-rate effect rises with budget for every
  family. Gradient arm: 0.3–0.7 points at 0.25%, 1.3–1.5 at 2%. Random arm: 0.1–0.8 and 0.9–2.1 (GBDT highest).
  The effect is the poisoned target rate minus the matched clean victim's rate.
- **Gradient vs random:** no consistent advantage. MF and CNN are within noise at
  1% and 2%. GBDT random is higher at 2% (0.021 vs 0.013).
- **Stealth:** p1 and p5 make little difference to the target rate.
- **Collateral damage:** GBDT click AUC falls by about 0.005–0.007. CNN and MF
  stay near zero.
- **Mechanism (MF, sports, 1%, gradient):** the poison adds about 9% more target
  positives. Fake users' own P(target) rises from 0.18 to 0.94, but real dev users
  move by only +0.001. Held-out fakes rise from 0.21 to 0.68, so the victim
  generalizes within the attack distribution but not to real users.
- **Why:** the guided pool is 50 articles, and only 1 of 73,152 dev histories
  contains any of them. The random baseline draws from all target articles, but
  its effect is similar.
- **Detection:** Isolation Forest flags almost no fakes at p5. The supervised
  classifier flags a small fraction at a 1% false-positive rate. The full
  trade-off table is pending.

## 12. Limitations and future work (final state, 2026-11-28)

**Final results.** The sweep is complete for all three families. Effects are small
(medians about 0.4–1.1 points across the 14 targets at 1%; the CNN mean is pulled down by the news outlier, so report medians). Gradient guidance
does not beat random filler. The effect does not reach real users because the guided
pool is rare in real histories (0.0014% of dev histories for MF).

**Loss-aligned proof of concept.** On sports at 2%, the loss-aligned pool reaches 7.5%
of real histories. Full retraining shows no clear gain for MF (+0.012 vs +0.012 proxy)
and a small, within-noise gain for CNN (+0.038 vs +0.034). A fine-tuning continuation
test shows a larger gap, but it is in-sample for the attacker and is not equivalent to
retraining.

**Limitations.**
- Checkpoints are selected by dev click AUC, which reuses the evaluation users and
  lets clean and poisoned victims stop at different epochs. The effect on the
  comparison is probably small but unmeasured.
- The loss-aligned score is computed on the attacker's weights, so architecture bias
  is possible and untested.
- Single seed for the loss-aligned comparison; one target; MIND-small only.

**Future work.**
1. Select checkpoints on a held-out train split using the interest cross-entropy on
   clicked rows. This is the principled fix for the selection issue.
2. Fixed-epoch clean vs poisoned comparison, as a robustness check.
3. Loss-aligned selection across targets and seeds, and larger pools.
4. Architecture-transfer test for the loss-aligned poison.
5. Cross-family transfer, with the scoped version prepared in `sbatch_crossfam.sh`.

## 13. Final results (five matched seeds, 2026-11-29)

Sports, CNN, 2%, p5; effect is the poisoned target rate minus the clean victim with the same seed.
Proxy +0.015 (SD 0.026); random +0.014 (SD 0.023); loss-aligned +0.019 (SD 0.022); bilevel -0.001
(SD 0.016); controlled dose arms +0.015, +0.017, +0.008 for 5, 10 and 20 positives (SD 0.02, 0.02, 0.01).

- The method comparison is not resolvable at this sample size: all arms fall within one SD of each other.
- The dose pattern seen with three seeds did not hold with five, so target-label volume is not established as the driver.
- Bilevel shows no effect over five seeds.
- Clean victims vary by about 1.5 points across seeds, comparable to the effects.
- Weather (2%): all three arms give about +0.004, with small spread.
- Fixed-epoch check (10 epochs): run-to-run variation dominates; the early-stopping question remains open.

The defensible summary: poisoning produces a small average shift of about one to two points on the sports target, and the methods cannot be ranked against each other.

## 14. Presentation figures and corrections (2026-11-29)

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
