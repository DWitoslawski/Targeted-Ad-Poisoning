# Presentation outline (15-18 min, conference format)

Working title: *Gray-box data poisoning of ad-interest profilers: a measured, mostly negative result*

| # | Slide | Time | Key content | Source |
|---|---|---|---|---|
| 1 | Title | 0:15 | Team, course, one-line claim | — |
| 2 | Motivation | 1:00 | Profilers infer interests from click history; users cannot change what the profiler learns from others | proposal |
| 3 | Our idea | 0:45 | User-side poisoning: a small budget of fake histories shifts a retrained profiler toward a target category | — |
| 4 | Research questions | 0:30 | Does poisoning move real users? Does targeted selection beat random filler? Is it detectable? | — |
| 5 | Related work: privacy noise | 0:45 | TrackMeNot, AdNauseam: random click noise as the baseline | tracker |
| 6 | Related work: poisoning | 1:00 | DPA2DL (NDSS 2021), gradient-passing (RecSys 2024), HARPO; poisoning surveys | tracker |
| 7 | Where we sit | 0:30 | Gray-box, implicit feedback (MIND), stealth-constrained fakes | — |
| 8 | Threat model | 0:45 | Attacker knows the victim's family, not its configuration or seed; same training data | CLAUDE.md |
| 9 | The three profilers | 0:45 | CNN over history, MF with mean-pooled item vectors, GBDT on hand-built features; click and interest heads | models |
| 10 | Attack pipeline | 1:00 | Choose target and budget → fake histories → choose target articles → stealth check → retrain → measure | figure (pipeline diagram) |
| 11 | Guidance and baselines | 0:45 | Proxy (MF linear, CNN saliency, GBDT query), random filler, loss-aligned and bilevel as extensions | attack code |
| 12 | Stealth constraint | 0:30 | Rejection sampling on four features at the real p5-p95 range | CLAUDE.md |
| 13 | Data and splits | 0:45 | MIND-small; train Nov 9-14, dev Nov 15; dev is the evaluation set; MIND-large out of scope | PROJECT_SUMMARY §2 |
| 14 | Experimental grid | 0:45 | 14 targets at 1% (all families); 5 pre-registered targets over budgets, stealth and seeds | make_sweep.py |
| 15 | Metric | 0:30 | Effect = poisoned target rate minus matched clean victim (same seed); collateral AUC | eval_transfer.py |
| 16 | Effect vs budget | 1:00 | Figure 1: effect rises from about 0.3-0.7 to about 1.3-1.5 points | fig1 |
| 17 | Guidance vs random | 1:00 | Figure 2 and paired test: no consistent advantage, CIs within about ±0.4 points | fig2, paired_test.csv |
| 18 | Why it does not reach users | 1:00 | Figure 5: pool coverage 0.0014% vs 7.5%; held-out fakes rise 0.21 to 0.68, real users barely move | fig5, diagnostics |
| 19 | Where the gain comes from | 0:45 | Figure 3: category displacement, mostly from news (CNN), finance and lifestyle (MF) | fig3 |
| 20 | Click ranking and collateral | 0:45 | Figure 4: CNN ranks targets higher, GBDT lower; GBDT click AUC drops about 0.005-0.007 | fig4 |
| 21 | Stealth vs effect | 0:45 | Figure 6: detectors flag few fakes; no detectable trade-off in this range | fig6 |
| 22 | Preliminary: loss-aligned and bilevel | 1:00 | Five seeds: loss-aligned +0.019, bilevel -0.001, both within noise of proxy and random | seed_effects_sports.csv |
| 23 | Demo (optional) | 0:45 | Static: one fake history, clean vs poisoned predicted interest | diagnose_poison.py output |
| 24 | Limitations | 0:45 | MIND-small only; dev-based checkpoint selection; seed noise ~1.5 points; cross-family not run | notes §limitations |
| 25 | Conclusion and future work | 0:45 | Small real shift, guidance does not help here; interest-based held-out selection; bilevel with more compute; MIND-large | — |
| 26 | Questions | — | — | — |

**Message to land:** poisoning moves real users by about one to two points at this budget; the strategies cannot be told apart; the reasons are the pool reach problem and seed-level noise. Present it as a measured negative-to-mixed result, not as an effective attack.

**Do not claim:** that loss-aligned or bilevel is better; that target-label volume drives the effect; anything about MIND-large or cross-family transfer.

**Timing check:** the rough sum is about 16 minutes; cut slides 5-7 to 2 minutes if running long.
