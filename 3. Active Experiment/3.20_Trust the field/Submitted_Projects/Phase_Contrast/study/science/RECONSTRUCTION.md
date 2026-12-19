# Did the specimen move before averaging finished?

A clean average can describe the state *after* the event. Here the analyst wants the initial, piston-centered detector phase and its two spatial derivatives. All alternatives see the same 16 object and 16 reference frames. The full reconstruction pays for all 32, even if a separate scalar decision could have ended earlier.

![Complete map recovery under motion, with a stationary control](figures/phase.png)

## The comparison

The propagated camera has a stationary condition and two changing conditions. Two time-dependent features contribute to each changing specimen. The second process is complete by pair two. The narrower version multiplies three width parameters of its moving front by 0.45. The initial state is present in pair one. The detector, phase convention and comparison thresholds stay fixed.

The weighted reference estimate aligns the constant phase offset of each wave and sums complex sidebands with estimated fringe visibility weights. The physical fit chooses between a registered average and a localized change estimate. The smaller learned control fits 14 responses to temporal differences. The adaptive correction retains those signals and includes a physical adjustment and residuals weighted by local shot noise, peaks and excess power. The nonlinear features are specified in advance. A regularized regression fits 61 shared response coefficients on 1,920 simulated sequences. There is no new fit on any of the three assessment panels. No predictor receives the population label.

Each method estimates the same 128 × 128 image. The correction has zero spatial mean and stays inside the original eight-bin Fourier aperture. The fit weights a residual Fourier mode by 1 + 25 sin²(2πkₓ/128) + 25 sin²(2πkᵧ/128), using the centered-difference response and the squared ratio of the two tolerances. A small mean loss does not guarantee success everywhere.

A **complete valid map** requires every phase value in the 112 × 112 interior to lie within 80 mrad, and every centered x and y derivative within 16 mrad/pixel. Allow a further horizontal ramp of either sign by adding 10 × |x−63.5|/64 mrad to absolute phase error and 10/64 mrad/pixel to the horizontal derivative error. This calculation assumes an independently justified bound. It does not measure one.

## The changing-field result repeated

These are attempts, including every failed map. Each row combines equally many fields of the two changing types within one study. The separate assessments share fitted coefficients. They test fresh scenes under represented conditions.

| Changing fields | Weighted | Physical fit | Linear correction | Adaptive correction | Switched correction |
|---|---:|---:|---:|---:|---:|
| [Initial study, 1,600](data/phase/summary.csv) | 328 | 488 | 615 | 824 | Unavailable |
| [Repeat, 1,600](data/repeat/summary.csv) | 345 | 497 | 566 | 780 | 729 |
| [Display study, 960](data/display/maps.csv) | 239 | 320 | 388 | 489 | 461 |

On the repeat, **214 more complete maps** than linear is a 13.38 percentage point gain. A conservative post hoc 95% lower bound against the 19 alternatives excluding both adaptive variants is 4.21 points. The switched version shares the same underlying correction and trailed it by 51 maps. The corresponding conservative calculation does not establish a positive lower limit against this variant. [Uncertainty and comparison families](UNCERTAINTY.md)

In the latest study the adaptive gain over physical fitting was 17.60 points [4.97, 29.85]. Its gain over linear was 10.52 points [−2.16, 22.97]. These are simultaneous 95% bounds from aggregate counts for the latest panel. 471 of 960 changing fields still failed. [Source contrasts](data/display/mix_bounds.csv)

## What the primary tests found

**Initial test.** Add the 800 stationary attempts. Adaptive recovered 1,608/2,400 complete fields versus 1,407 for linear, the strongest complete-map comparator. The paired difference was +8.38 points [7.04, 9.79]. Mean normalized error fell 5.92% [5.61, 6.22] against the best mean-error comparator, the local physical fit. The stationary error rose 3.78% against weighting, exceeding the 2% allowance. The primary test failed. [Decision and intervals](data/phase/decision.json)

**Attempted remedy.** On a fresh 2,400-field main panel, a switch used weighted reconstruction unless the observed change statistic exceeded its static calibration cutoff. It recovered five stationary maps relative to always correcting, below the required eight, and lost 26 and 25 on the two changing conditions. Net change was −46 complete maps [−2.54, −1.29 points]. Mean normalized error improved 4.86% relative to the strongest of 19 original rivals, below the required 5%. The switch failed. Its extra 640 calibration sequences also add cost. [Decision](data/repeat/decision.json) · [Paired intervals](data/repeat/paired.csv) · [Setup sensitivity](data/repeat/utility.csv)

| Repeat, all 2,400 fields | Complete | Mean phase RMSE, mrad | Mean gradient-vector RMSE, mrad/pixel |
|---|---:|---:|---:|
| Weighted | 1,141 | 20.57 | 3.19 |
| Routed physical | 1,291 | 19.11 | 3.11 |
| Linear | 1,361 | 19.12 | 3.13 |
| Adaptive | 1,566 | 17.69 | 3.02 |
| Switched | 1,520 | 17.78 | 3.02 |

For each field the normalized error is the square root of the mean of the three mean-square errors divided by their respective squared tolerances. The vector gradient RMSE combines both components in quadrature. Table entries average field statistics. The separate 800 pulse stresses do not enter this mixture. [Rows with subset attempted and law main](data/repeat/summary.csv)

**Why the mix matters.** On the later 480 starter fields, weighting yielded 443 complete maps, switched correction 427 and adaptive 382. Adding this new family turned a loss of 21 switched maps across 1,440 propagated scenes into a gain of 24 over 1,920. A three-basis-function fit recovered 480/480 starter maps and 0/1,440 propagated maps. It uses the generator's exact phase subspace and discards other spatial frequencies. It is ineligible as an equal-resolution improvement. [Full-map diagnostic, including the narrow prior](data/display/maps.csv)

These success counts require synthetic truth. They cannot identify which pixels of an unknown specimen are safe to show. [Reporting test](REPORTING.md)
