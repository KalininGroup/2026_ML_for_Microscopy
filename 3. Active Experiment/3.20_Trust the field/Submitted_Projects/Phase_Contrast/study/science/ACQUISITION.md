# When should another pair be acquired?

The replay measures mean phase in the right rectangle minus the mean in the left. Rows 42–84 and columns 80–111 define the right region. The left uses the same rows and columns 16–47. Indices start at zero. A pair costs **one object and one reference frame**. Every refusal pays for the observed prefix. A 16-pair spatial analysis always costs 32 frames. A prior scalar stop cannot supply the unobserved tail.

A scalar is **wrong** if its absolute error exceeds 30 mrad. It is **vulnerable** if the error exceeds 20 mrad, because a further unobserved 10 mrad discrepancy could then spoil it. A ±30 mrad tolerance band expresses a task requirement. It carries no universal confidence level.

From the repository root, `python3.12 -IBS check_acquisition.py` recomputes the frame totals, checks paired report counts and verifies the exact-default comparison. It reads only archived aggregate records and the starter calibration setting. The [five deterministic examples](../README.md#follow-one-decision) illustrate control flow separately.

## What helped across variable conditions

![Changing reconstruction alone and changing the forecast alone](figures/acquisition.png)

**Archived comparison.** Each of eight conditions contributed 2,400 simulated fields. One varies counts and visibility in the starter generator. The others vary fringe history or specimen behavior. The exact generator default and the separate late-brightening stress are outside these 19,200 attempts.

At 4, 8 or 16 pairs, a combined information score of 64 triggers an immediate report for Compact, quadratic, projection and waiting. The harmonic mean limits the contribution of a strong arm when the other has weak fringes. Below 64 at 4 or 8 pairs, a forecast can end collection without reporting. At 16 pairs a shortfall always means decline. The [model and calibration record](FORECASTS.md) explains the separate forecast cutoffs. A forecast cannot override a qualifying reading.

| Method | Issued / 19,200 | Wrong | Vulnerable | Total frames | Full width, mrad | Empirical coverage among reports | Phase RMSE, mrad | Gradient RMSE, mrad/pixel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed 4 pairs, phase mean | 19,200 | 5,653 | 8,171 | 153,600 | 745.27 | 98.41% | 230.89 | 81.61 |
| Fixed 16 pairs, phase mean | 19,200 | 3,352 | 4,871 | 614,400 | 178.11 | 98.64% | 93.25 | 32.07 |
| Starter | 9,222 | 103 | 513 | 450,680 | 46.50 | 96.20% | 21.61 | 4.33 |
| Adjusted starter | 8,113 | 72 | 359 | 467,208 | 42.87 | 96.06% | 20.33 | 4.07 |
| Waiting | 8,028 | 2 | 96 | 566,296 | 60 | 99.98% | 16.27 | 3.24 |
| Power projection | 7,798 | 2 | 95 | 407,680 | 60 | 99.97% | 16.26 | 3.24 |
| Quadratic logistic | 8,016 | 2 | 95 | 460,992 | 60 | 99.98% | 16.27 | 3.24 |
| Compact | 8,002 | 2 | 95 | 398,944 | 60 | 99.98% | 16.27 | 3.24 |

Widths and root-mean-square errors average over **issued fields**. The four upper rows average reconstructed phase maps and use Student intervals. Waiting and its forecast variants use a fixed tolerance width. Coverage is the empirical fraction whose own interval contains truth. Wide intervals can cover a badly wrong point estimate. [All 13 methods and denominators](eight-conditions.csv) · [Each simulated condition](data/matched/summary.csv)

### What produced the gain?

**Change only the estimator.** At the same 8,002 issued stops with the same 398,944-frame budget, averaging phase maps reconstructed separately for each pair gave **523 wrong reports**. Aligning and weighting the complex waves in each arm, summing them, and then extracting phase gave **two**. This comparison changes alignment, weights and when phase is extracted. It cannot isolate the weights alone. See the [phase-map average](../holography/stopping/serial.py), [complex-wave combination](../holography/stopping/measure.py) and [paired counts](data/matched/comparisons.csv) for `pair_compact` versus `compact`.

**Change only the forecast.** With the same complex-wave estimator and the 64 reporting threshold, Compact used **13.46% fewer frames than quadratic logistic forecasting** [13.08%, 13.85%]. It saved 62,048 frames and issued 14 fewer reports. Each issued two readings with errors above 30 mrad. Both issued at the same look on 7,997 attempts. Compact alone issued five and quadratic alone issued 19. Of the saved frames, 61,784 came from 11,179 attempts both declined.

**Compare with a simple projection.** Compact saved **2.14% versus power projection** [1.51%, 2.75%] and issued 204 more readings. On the variable-count starter subset, projection returned the same 1,145 reports at the same looks for 38,992 versus Compact’s 47,264 frames.

**Compare complete workflows.** Compact used **14.61% fewer frames than the adjusted starter** [13.90%, 15.32%] and made 70 fewer nominal errors. The adjustment used 9,600 other histories and 307,200 simulation frames to choose a [27.212 mrad half-width cutoff](data/matched/tolerance.json) matching Compact's 4,029 calibration reports. That cutoff changed only the starter comparator. The 30 mrad grading threshold remained fixed. Test reporting rates were 41.68% and 42.26%. The observed difference of −0.58 percentage points met the one-point margin, but the paired interval [−1.14, −0.02] extends beyond it. Only 6,375 reports were common. The unchanged starter spent fewer frames per report than Compact, 48.87 versus 49.86.

The [archived 95% intervals](data/matched/bootstrap.csv) use 10,000 paired resamples of whole histories within conditions. They condition on the fitted policies and cutoffs. See the [original decisions](data/matched/verdict.json) for separate workflow and forecast tests.

### What did an early stop sacrifice?

A rejected map can be much worse than an issued one. These mean errors include **every terminal estimate**, even when no scalar was issued.

| Method | Issued / attempts | Mean phase RMSE, mrad | Mean gradient RMSE, mrad/pixel |
|---|---:|---:|---:|
| Fixed 16, arithmetic | 100.00% | 93.25 | 32.07 |
| Power projection | 40.61% | 34.40 | 6.86 |
| Quadratic logistic | 41.75% | 40.47 | 9.29 |
| Compact | 41.68% | 77.18 | 22.83 |

**Discard refused maps.** Waiting gave 24.61 mrad mean phase RMSE across all attempts. Compact used more simulated specimen counts per pixel in aggregate than the unchanged starter, approximately 14.93 versus 14.62 million. Frame savings alone cannot establish a dose or hardware time reduction.

## Why the default may produce no report

![Information at the three looks and the reporting tradeoff for two fixed settings](figures/scalar.png)

**Recovery note.** All forecasts and timings were locked before an interruption. The digest of the retained grading batches was made afterward. Two independent inventories agreed. The continuation kept 108 complete batches and processed only the 312 missing ones. No report choices or thresholds changed. [Full recovery record](../evidence/recovery/README.md)

The public generator defaults to 30 counts per pixel and visibility 0.35. There are six different demonstration settings. In a fresh comparison of 25 policies, each setting including the default had 600 independent simulated histories. The look schedule was 4, 8 or 16 pairs. With balanced arms, harmonic information is approximately pairs × counts × visibility². At the default it reaches only about 58.8 at the last look.

| Exact setting | Rule | Issued | Wrong | Vulnerable | Frames |
|---|---|---:|---:|---:|---:|
| Default, 30 and .35 | Wait at 64 or Compact | 0 | Undefined | Undefined | 19,200 |
| Default | Projection at 48 | 600 | 0 | 19 | 19,200 |
| Default | Each fixed 16-pair control | 600 | 0 | 19 | 19,200 |
| Demonstration, 50 and .35 | Wait at 64 | 600 | 0 | 6 | 19,200 |
| Same brighter setting | Projection at 48 | 600 | 5 | 30 | 9,600 |

At this setting Compact and each fixed 16-pair control spent the same **9,600 specimen and 9,600 vacuum frames**. The count of 19,200 here denotes frames across 600 attempts. No issues means conditional risk is undefined. The **availability test passed** for projection at 48. The observed information at 16 pairs ranged from 58.51 to 59.22. Lowering the threshold allowed all readings, with a one-sided 95% vulnerability limit of 4.61%. Three fixed methods tied these counts and cost. A fixed pooled estimate is a strong starting point on this known source. A refusal is appropriate if the needed reliability assumptions are unavailable.

In the brighter setting the earlier issue at eight pairs raised the vulnerability upper bound to 6.72%, above 5%. The economic test on the six demonstration settings failed even though Projection 48 spent 62,400 versus 105,600 frames for Wait 48. The simpler static rule at 48 had the same 600 reports, five wrong and 30 vulnerable for only 33,600 frames on that mix. It shares the same reliability problem. Keep each setting visible. [Recovered tables and validation](../evidence/recovery/README.md) · [Measured information](../evidence/recovery/aggregates/information.csv) · [Every fixed and adaptive arm](../evidence/recovery/aggregates/summary.csv)

## What an early refusal can lose

- In an independent [late-recovery check](data/protection/summary.csv), Compact missed 228 of 2,842 readings available after a sudden brightness increase. A protection rule restored all 228 at an extra 5,520 frames on those 4,800 attempts. Across all nine conditions, the protection rule saved 0.94% [0.86%, 1.02%] against the strongest eligible brightness control, below the 5% target. [Paired savings](data/protection/bootstrap.csv) [Decision](data/protection/verdict.json)
- In a [36,000-attempt comparison](data/boost/summary.csv), intermediate boosted refusals met the individual retention and vulnerability limits in all nine conditions. They saved only 3.06% versus scheduled Rescue, below the 5% target. [Decision](data/boost/decision.json)
- In another [36,000-attempt comparison](data/union/summary.csv), combining physical and learned refusals achieved 5.29% savings, but missed 20 of 1,327 opportunities under damage. The one-sided upper loss limit was 2.18% against the 2% ceiling. [Decision](data/union/decision.json)

The last two panels each had 32,000 independent main clusters. Paired histories can share a prefix through pair eight while differing later. Several policies use different training budgets. The intermediate models drew on 10,800 development and 14,400 calibration histories, 806,400 full-history simulation frames. These were separate fits for intervening looks. See the [original scheduled fits](FORECASTS.md) for Compact and quadratic. [Serial timing](data/boost/cost.csv) · [Combined-rule timing](data/union/cost.csv). Processing costs are implementation-specific. No acquisition-time gain on a live detector was measured.
