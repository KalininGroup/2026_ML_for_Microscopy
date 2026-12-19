# When can a STEM analyst skip image completion?

**For the tested WSe₂ simulations, scoring the observed pixels directly reduced processing time. Whether the shorter computation saved an analyst work depended on the detector and the number of sites sent for inspection.** Each comparison gives both readers exactly the same measured positions and intensities. No result here demonstrates lower measured dose, hardware scan time or chemical accuracy.

[Challenge scope](../CHALLENGE.md) · [EMSeek benchmarks](EMSEEK.md) · [Calibration and sparse defects](READOUT.md) · [Evidence index](data/README.md) · [Checks](CHECKS.md) · [Evidence guide](../RELEASE.md)

## Which result answers which question?

| Question | Evidence | Decision boundary |
|---|---|---|
| Does completion help the trained networks on EMSeek? | [21 reused simulations](EMSEEK.md), original and noisy views. At 20%, pooled F1 was 0.8666 direct versus 0.8631 completed. Warm medians were 52.34 and 71.48 ms. | Both first reached the pooled targets at the same tested fraction. Neither met both accuracy targets on noisy views alone at any tested fraction. Historical networks and the runnable physical reader are separate. |
| Does direct physical scoring work on the camera it models? | [564 fresh simulated fields](data/confirmation/summary.csv). At 20%, pooled F1 was 0.97135 direct versus 0.96694 completed. The paired difference of +0.442 percentage points [0.365, 0.518] lay inside the planned ±1-point band. | Direct passed only 60 of 120 fields with one to four defects. On [EMSeek](data/emseek/summary.csv), its pooled recall fell to 28.6% and completion reached 19.1%. |
| Does optimization eliminate the speed difference? | [48 separate simulated fields](data/timing/contrasts.csv). Equally optimized direct scoring took 38.83 ms versus 59.51 ms after completion. | Both met the 100 ms software target on this Mac. Acquisition, motion, image generation, I/O and setup were outside the clock. |
| Does a silent reader mean an intact field? | [One further 720-field test](../evidence/recovery/README.md). A calibration prevented a one-site list even though the top-ranked location was right in 360 of 384 singleton views. | Treat silence as inconclusive. Audit whether a one-site list is possible and validate both alarms and misses on compatible independent fields. |

## Matched physical comparison

The physical readers fit the projected lattice from measured pixels. Direct scoring estimates an intensity deficit from measured neighborhoods. The alternative estimates a periodic cell, interpolates local residuals, restores all observed values, then applies the physical score. Each uses its own intact-field calibration and the same list rule. The procedure uses a physical prior close to this camera. It has no trained neural detector.

The confirmation used independent single-layer simulations at 80 keV, a 25 mrad probe, a 74–181 mrad annular detector and a nominal 80,000 incident electrons per Å² of visited area. The model approximates coherent thin scattering and includes shot noise, background, read noise and variation in pose and optics. The extra stress adds Gaussian noise with SD 0.25 times the measured intensity spread. A parent is one simulated field with all its masks and both digital versions. These versions are paired. A single measurement budget is charged for each mask and field.

There were 144 intact fields and 60 fields in each of seven vacancy bands, 1, 2–4, 5–39, 40–57, 58–74, 75–148 and 149. Each target is the original projected Se column midpoint before removal of one atom. One-to-one matches within 3 px maximize the number matched, then minimize distance. At 20% the same 24,300 target locations each appear twice. Positive-field success requires precision ≥90% and recall ≥75% separately on both versions. An alarm or withdrawal on either version of an intact field is an incident.

| 20% Continuous rule | Direct | Completion first |
|---|---:|---:|
| Correct calls / all calls | 46,518 / 47,180 | 45,781 / 46,093 |
| Missed targets / false calls | 2,082 / 662 | 2,819 / 312 |
| Precision / recall | 98.60% / 95.72% | 99.32% / 94.20% |
| Mean distance on matches | 0.10883 px | 0.10880 px |
| Native / noisy F1 | 0.99466 / 0.94709 | 0.99725 / 0.93481 |
| Successful positive fields | 350/420 | 334/420 |
| Intact incidents | 0/144 | 0/144 |

Direct gained 19 successful fields and lost three, a net +3.81 points [1.67, 5.95]. The one-sided 95% upper bound on any incident across either reader and both versions was 2.06%. This describes one calibration. [Repeating calibration](READOUT.md) changed the result. The paired 95% ranges here resample whole parents 10,000 times within burden bands and omit calibration uncertainty. [Paired counts](data/confirmation/paired.csv) · [F1 and timing](data/confirmation/contrasts.csv) · [Rate intervals](data/confirmation/uncertainty.csv)

## What a human reviewer pays

Direct added 737 hits and 350 false calls across 1,128 views. If an extra false inspection costs more than 737 / 350 ≈ **2.11 correct hits**, completion has higher utility under that cost model. At a cost of four, direct gives up 663 hit equivalents. These are illustrative values. No human review cost was measured.

| Fixed number reviewed on every view | Direct hits | Completed hits |
|---|---:|---:|
| 1 | 826 | 828 |
| 10 | 6,407 | 6,405 |
| 40 | 22,267 | 22,273 |
| 150 | 48,225 | 48,259 |

At those matched review budgets neither reader dominated. On the same panel a different tuned list rule reversed the pooled F1 order to 0.95966 direct versus 0.96346 completed. Forced lists also propose sites in intact fields. [Underlying table](data/confirmation/summary.csv) · [Inspection tradeoffs](data/confirmation/tradeoffs.csv) · [Adjust the illustrative costs](../optimized/README.md)

![Separate physical-reader studies. Optimized direct scoring saved 20.68 milliseconds. In the accuracy test the advantage from 737 extra hits disappears if a false call costs 2.11 hits.](figures/tradeoff.png)

The timing study used 12 fields each with 0, 1, 30 and 149 defects. Each field contributed two views and four balanced repetitions per path, yielding 384 calls per path. The primary clock starts at mask creation and includes packet handling, fresh registration, scoring and output. The median of the field medians was 55.38 versus 154.43 ms originally and **38.83 versus 59.51 ms** after optimization. The latter gap was 20.68 ms [20.42, 20.96] across 48 fields. Raw optimized p95 was 44.42 versus 65.53 ms. All 768 reference comparisons preserved returned scores, ordering and coordinates, including eight charged fallbacks in the direct reader. This was a numerical parity study on a separate panel. No labels were scored there. [Timing distributions](data/timing/times.csv) · [Parity](data/timing/parity-summary.csv) · [Fallbacks](data/timing/counts.csv)

## What fraction is enough?

On the original physical implementation the first tested direct fraction meeting pooled accuracy and speed was 15%. Requiring both noise conditions separately raised it to 17.5%. Requiring the per-reader intact-incident upper bound ≤5% raised it to 20%. For example, 17.5% gave 11 incidents on 144 intact fields. These are a discrete sweep with fraction-specific calibrations, not a universal minimum. The later optimized timing comparison covers 20% only. [Operating conditions](data/confirmation/operating.csv) · [Sampling cost](data/confirmation/cost.csv)

## Verify the evidence

From `study/science/` run `python3 -IBS verify.py` to check aggregate identities, table hashes and figures. For the separate recovered experiment use `python3 -IBS ../evidence/recovery/verify.py` from here. See the [reproduction guide](data/README.md) for the limits of these checks and the plot sources.
