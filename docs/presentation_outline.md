# Presentation outline (15-18 min, conference format)

Working title: *Gray-box data poisoning of ad-interest profilers: a measured, mostly negative result*

| # | Slide | Time | Key content | Source |
|---|---|---|---|---|
| 1 | Title | 0:10 | Team, course | — |
| 2 | Motivation | 0:40 | Profilers infer interests from click history; users cannot change what the profiler learns from others | proposal |
| 3 | Our idea | 0:40 | User-side poisoning: a small budget of fake histories shifts a retrained profiler toward a target category | — |
| 4 | Research questions | 0:30 | RQ1: does poisoning move real users? RQ2: does targeted selection beat random filler? RQ3: is it detectable? | — |
| 5 | Related work: privacy noise | 0:30 | TrackMeNot, AdNauseam: random click noise as the baseline | tracker |
| 6 | Related work: poisoning | 0:40 | DPA2DL (NDSS 2021), gradient-passing (RecSys 2024), HARPO; poisoning surveys | tracker |
| 7 | Threat model | 0:40 | Gray-box: attacker knows the victim's family, not its configuration or seed; same training data | project notes |
| 8 | The three profilers | 0:40 | CNN over history, MF with mean-pooled item vectors, GBDT on hand-built features; click and interest heads | models |
| 9 | Attack pipeline | 0:40 | Choose target and budget → fake histories → choose target articles → stealth check → retrain → measure | pipeline diagram |
| 10 | Guidance and baselines | 0:30 | Proxy (MF linear, CNN saliency, GBDT query), random filler; loss-aligned and bilevel as extensions | attack code |
| 11 | Stealth constraint | 0:25 | Rejection sampling on four features at the real p5-p95 range | project notes |
| 12 | Data and experimental grid | 0:50 | MIND-small; train Nov 9-14, dev Nov 15 (evaluation set); 14 targets at 1%; 5 pre-registered targets over budgets, stealth and seeds; MIND-large out of scope | PROJECT_SUMMARY §2, make_sweep.py |
| 13 | Metric | 0:25 | Effect = poisoned target rate minus matched clean victim (same seed); collateral AUC | eval_transfer.py |
| 14 | RQ1 — Effect vs budget | 1:00 | Gradient arm: 0.3-0.7 points at 0.25%, 1.3-1.5 at 2%; random arm reaches up to 2.1 points for GBDT at 2%; effects rise with budget in every family | fig1 |
| 15 | RQ2 — Guidance vs random | 1:00 | Paired test over 14 targets: no consistent advantage, mean differences within about ±0.4 points | fig2, paired_test.csv |
| 16 | Effect across all 14 targets | 0:40 | Medians about 0.4-1.1 points for every arm; news is the majority class and saturates the argmax metric, so it is annotated, not averaged away | fig_target_box |
| 17 | Why it does not reach users | 0:45 | Pool coverage 0.0014% vs 7.5%; held-out fakes rise 0.21 to 0.68, real users barely move | fig5, diagnostics |
| 18 | Where the change lands | 0:45 | These are shifts in predicted probability on real dev users, small in size: news loses most for CNN, finance and lifestyle for MF | fig3 |
| 19 | Click ranking and collateral | 0:40 | CNN ranks target articles higher; GBDT ranks them lower and loses about 0.005-0.007 click AUC | fig4 |
| 20 | Collateral cost across runs | 0:30 | Click-AUC change vs effect for every sweep run: GBDT pays a cost CNN and MF do not | fig_collateral |
| 21 | RQ3 — Stealth vs effect | 0:40 | Isolation Forest flags 0 of 500 fakes at 1% real FPR (95% upper bound about 0.6%, rule of three, so not a floor effect); the supervised detector flags a small share; no detectable trade-off in this range | fig6 |
| 22 | Stealth score distributions | 0:30 | Real and fake Isolation Forest scores barely separate; the stealth constraint does its job | fig_stealth_scores |
| 23 | The seed noise floor | 0:40 | CNN: clean victims with the same config differ by about 1.5 points (SD) across five seeds, as large as the effects; MF has one clean seed and GBDT three, so their spread is not estimated | fig_clean_noise |
| 24 | Loss-aligned and bilevel extensions (5 seeds) | 1:00 | Five matched seeds per arm: loss-aligned +1.9 points, bilevel -0.1 points, both within the spread of proxy and random | fig_seed_strip |
| 25 | Demo: a fake user, not a real user | 0:40 | A held-out fake user (never in training): P(sports) 0.20 to 1.00 under the poisoned CNN. Across 1,000 held-out fakes, 92.5% exceed 0.5 vs 9.6% clean. Fakes are not real users: real dev users move by about +0.001 on average (slide 18) | demo_fake_user.py output |
| 26 | Limitations | 0:40 | MIND-small only; dev-based checkpoint selection; single target for the extensions; seed noise ~1.5 points; cross-family not run | notes §limitations |
| 27 | Conclusion and future work | 0:50 | Small real shift; guidance does not help here. Future work: the poison teaches a pattern real users rarely share (fakes and real users use different articles). Candidate fixes, untested: draw target clicks from articles real users click; make fake histories look more like real ones while keeping target signal; larger pools; interest-based held-out selection; bilevel with more compute; MIND-large | — |
| 28 | Questions | — | — | — |
| 29 | Backup: seed-matched effects table | — | Five-seed means and SDs per arm | seed_effects_sports.csv |

**Message to land:** poisoning moves real users by about one to two points at this budget; the strategies cannot be told apart; the reasons are the pool reach problem and seed-level noise. Present it as a measured negative-to-mixed result, not as an effective attack.

**Do not claim:** that loss-aligned or bilevel is better; that target-label volume drives the effect; anything about MIND-large or cross-family transfer. The CNN mean over all targets is distorted by the news outlier; report medians.

**Timing check:** the main body (slides 1-27) sums to about 17.5 minutes; times are m:ss. Slides 28-29 are not timed.
