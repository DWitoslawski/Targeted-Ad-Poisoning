# Project summary: gray-box data poisoning of ad-interest profilers

CS 789 (Private & Secure AI) course project, University of Nevada, Las Vegas. Authors:
Daniel Witoslawski and Ian Wakayu. The write-up is `CS789_Final_Report.pdf` (ICML format).
This file is a short record of the final state. `README.md` covers how to run the code.

## Question

Can a user who controls only its own click history shift an interest profiler toward a
chosen category by injecting a small, bounded number of fake histories? Does targeted
selection of the injected articles beat random filler?

## Setting

- **Data:** MIND-small (training split Nov 9–14, 2019; dev split Nov 15, 2019, used as the
  evaluation set because MIND-small has no public test labels). 50,000 training users;
  dev has 73,152 impressions.
- **Threat model:** gray-box. The attacker knows the victim's family (CNN, MF or GBDT) and
  the public training data. It does not know the victim's configuration or seed. Victims
  differ from attackers in size, seed and learning rate. Cross-family transfer was not run.
- **Profilers:** each has a click head and an interest head. The interest loss is weighted
  0.3 against the click loss; this weight was not varied.
  - *CNN:* Doc2Vec title embeddings (100-d), a convolution over the 50-click history,
    masked max-pooling.
  - *MF:* learned item embeddings, user vector = mean of clicked embeddings.
  - *GBDT:* two XGBoost models on 22 hand-built features.
- **Poison:** fake histories with length and target share drawn from real users. Five target
  clicks and four popularity-sampled negatives per positive. Budgets 0.25%, 0.5%, 1%, 2%.
- **Stealth:** each fake's four profile features (history length, category entropy, repeat
  rate, target share) must fall inside the real users' 5th–95th percentile range (p5), or
  the 1st–99th range (p1) for a looser variant. Rejection sampling, up to 200 tries.
- **Target selection:** proxy (gradient-guided on the attacker's own model), random filler,
  and two extensions evaluated on one configuration (sports, 2%, p5): loss-aligned
  (proof of concept) and bilevel (unrolled).
- **Metric:** target rate = fraction of real dev impressions whose top interest category is
  the target. Effect = poisoned victim minus the clean victim with the same seed.

## Results

- **Budget:** the effect rises with budget in every family. Gradient arm: 0.3–0.7 points at
  0.25%, 1.3–1.5 at 2%. Random arm: up to 2.1 points (GBDT, 2%).
- **Guidance vs random:** no consistent advantage across 14 targets at 1%, p5. Mean paired
  differences lie within about ±0.4 points.
- **Coverage:** guided pools reach 0.0014% (MF) and 0.79% (CNN) of real dev histories, versus
  7.5% for loss-aligned pools. Held-out fakes learn the target (P(target) 0.21 → 0.68), but
  real users move little.
- **Five seeds (sports, CNN, 2%, p5):** proxy +1.46, random +1.35, loss-aligned +1.89,
  bilevel −0.14 points. Seed-to-seed SD of clean victims is about 1.5 points, so the methods
  do not separate.
- **Detection:** Isolation Forest flags 0 of 500 fakes at p5 (1% real-user threshold). A
  supervised logistic model flags a small share, mostly fakes resembling its training data.
- **Collateral:** click-AUC drops for GBDT (largest), with CNN and MF close to zero.

## Limitations

- MIND-small only. MIND-large was out of scope for the time available.
- Checkpoints are selected by dev click AUC, the same users used for the target rate. Clean
  and poisoned victims can stop at different epochs (MF clean victims reach the 50-epoch cap).
- Seed noise is comparable to the effects. Most comparisons use one to three seeds.
- Loss-aligned and bilevel results come from one target, one budget, and one architecture.
  Their scores use the attacker's own weights.
- The stealth check constrains each feature separately, not the joint distribution. The
  detectors see only the four stealth features.
- The interest-head weight (0.3) and architecture transfer were not tested.

## Issues found and fixed during development

- `--no-freeze_embeddings` could not be turned off with `store_true`; fixed with
  `BooleanOptionalAction`.
- The CNN saved the last epoch instead of the best; fixed to save the best dev-AUC checkpoint
  with patience-based early stopping.
- The dose test changed the fake histories when the positive count changed; fixed with
  `--separate_pos_rng`.
- A popular-aligned pool test used a median filter that did not change the pool. Its results
  were invalid, and the option was removed.
- `aggregate.py` mixed proof-of-concept results into the main tables. It now reads only the
  main sweep.

## Reproduction

See `README.md`. The tables and figures come from `results/runs.csv` and
`results/detect.csv`, which are consolidated from per-run JSON (git-ignored). Model
checkpoints and processed MIND arrays are also git-ignored and live on the shared filesystem.
