# How the acquisition forecasts were chosen

[Run the acquisition replay](../START-HERE.md) · [Compare costs and errors](ACQUISITION.md) · [13 methods on the eight-condition panel](eight-conditions.csv)

**A forecast can end collection early. Only the observed signal can authorize a reading.** At pairs 4, 8 and 16, the [controller](../holography/stopping/rules.py) first checks whether the harmonic information score of the two arms reaches **64**. Weak fringes in either arm can limit this score. If the score falls short at 4 or 8, the controller declines when the predicted chance of qualifying later is below its fixed cutoff. Otherwise it buys the next batch. At 16 pairs, a score below 64 always means decline.

The **30 mrad** limit grades an issued contrast against known simulation truth. The forecast scores rank the prospect of a later signal crossing. They give no calibrated probability that a reported phase is correct.

## Two forecasts, one training pool

Both models used 10,800 independent simulated histories from six equally represented conditions. The [15 input features](../holography/stopping/controller.py) summarize counts, fringe strength and projections of signal power using only observations available by that look. Training excluded histories already qualified. Its target was a later crossing of information 64 at **any pair through 16**. The two cutoffs below were then calibrated for report opportunities at **4, 8 and 16**.

| Look | Still unqualified and used for fitting | Later crossed 64 |
|---|---:|---:|
| 4 pairs | 10,687 | 4,480 |
| 8 pairs | 9,165 | 2,958 |

These are overlapping subsets of one pool. The [fit record](forecast/fit-counts.csv) pairs the original training log counts for these two looks with the corresponding checkpoint digests. The log's SHA-256 was `5adbaed2158f795f34eb259f5034ee8961f483ffcafb89bc7ec5096f1eb0bdfa`.

| Model | Frozen fit at each look | Shared refusal cutoff for both looks |
|---|---|---:|
| [Compact](../holography/stopping/tree.json) | 100 boosted trees with at most 9 leaves each | 0.012624723760532874 |
| [Quadratic logistic](../holography/stopping/quadratic.json) | 15 standardized features plus their 120 pairwise products including squares, standardized again | 0.005021631653219837 |

The historical Compact fit used histogram gradient boosting with a minimum of 30 samples per leaf, L2 penalty 2, no early stopping and random state 500 plus the look. Logistic regression used C = 0.08 and at most 1,200 iterations. [Model loading](../holography/stopping/policies.py) · [Numerical fingerprints](../holography/stopping/_pins.py)

## Separate calibration, audit and evaluation

Each row below uses a distinct set of simulated histories. The seed for a history is the row's base plus 10,000 times the zero-based condition index plus the within-condition index starting at zero. The condition order is `official`, `steady`, `smooth`, `episode`, `startup`, `oscillatory`, `hinge`, `damage`. The six-condition fit used the first six. The separate `step` stress used index 8 of the final assessment.

| Purpose | Histories per condition | Histories | Seed base |
|---|---:|---:|---:|
| Fit both scheduled forecasters | 1,800 × 6 | 10,800 | 41000000 |
| Propose refusal cutoffs | 3,600 × 8 | 28,800 | 47000000 |
| Audit 36 fixed policies | 4,000 × 8 | 32,000 | 48000000 |
| Earlier independent confirmation | 3,000 × 8 | 24,000 | 49000000 |
| Adjust the starter's interval cutoff only | 1,200 × 8 | 9,600 | 196261615000000 |
| **Reported eight-condition comparison** | **2,400 × 8** | **19,200** | **196261616000000** |
| Separate late-brightening stress | 2,400 × 1 | 2,400 | 196261616000000 |

**Choosing the refusal cutoffs.** For each history that would qualify without early refusal, keep its minimum forecast over scheduled looks *before* its first qualifying look. Use infinity if the first look already qualifies. In each condition with n such histories, take the largest rank r satisfying Pr[Binomial(n, 0.01) ≤ r − 1] ≤ 0.10. Sort the scores from smallest to largest and use the rth score. If no rank qualifies, disable early refusal. Take the smallest cutoff across conditions for each model. In both cases `episode` determined the result, rank 7 among 1,164 qualifiers. See [all 16 calibration rows](forecast/cutoffs.csv). This proposal still needed an independent audit.

**Choosing 64.** The [audit](forecast/audit.csv) crossed six policies, three information thresholds (64, 80, 96) and two report schedules (4/8/16 or every pair from 4 through 16). For each option, every condition had to clear two one-sided exact binomial upper limits with tail probability 0.05/36. At most 2% of opportunities could be lost relative to waiting at the same threshold and schedule. At most 5% of issued readings could exceed 20 mrad error, a guard against an additional externally bounded 10 mrad discrepancy. The reported Compact policy used the lowest passing threshold on the 4/8/16 schedule. Both forecasts passed at 64. Compact failed at 96. [All 36 decisions](forecast/decisions.csv) apply to these simulated conditions.

**Read the denominators carefully.** In the historical audit, `eligible` counts reports available by waiting, `bad` counts issued errors above 20 mrad, and `coverage` is the fraction of attempts issued. The later [comparison table](eight-conditions.csv) calls that fraction `issue_rate`. Its `coverage_per_issue` counts how often the reported interval contained truth among issued readings.

**Counting costs.** The [adjusted starter](data/matched/tolerance.json) used 9,600 full histories or 307,200 frames to match Compact's 4,029 calibration reports. The original 14,400-history calibration of an earlier cadence experiment did not supply the scheduled cutoffs. Another 806,400-frame training and calibration budget belongs to [later intermediate refusal models](ACQUISITION.md#what-an-early-refusal-can-lose). In the eight-condition comparison, generating every full history took 614,400 simulated frames. The reported **398,944** for Compact counts just the prefixes it purchased, including declines.

## Verify the stored evidence

From the repository root, run the [standard-library audit](forecast/check.py).

```sh
python3.12 -IBS study/science/forecast/check.py
```

Expect `36 options checked in 8 conditions each. Scheduled Compact selected 64.` The check verifies numerical fingerprints, recomputes ranks and the minimum cutoff, substitutes each stored upper limit into its binomial equation, and checks the policy choice. It uses aggregate records. Raw histories, individual forecast scores, original training checkpoints and bootstrap draws are excluded. Consequently it cannot refit the models or independently reconstruct the sorted scores.

The two numeric exports came from the same two original training checkpoints. A historical export check compared each predictor on 23 deterministic histories per look at absolute tolerance 10⁻¹⁰. The saved calibration extract retains the original `scheduled,64` rows for Compact and quadratic from a larger table with SHA-256 `6d0a8eddfb779fac20d58de4fc79d0e1ea368a23a84a9e842a2c5988f3de8056`. The [audit counts](forecast/audit.csv) and [decision summary](forecast/decisions.csv) are unchanged aggregate exports. The recorded setup gives no guarantee for an untested microscope or reference error.
