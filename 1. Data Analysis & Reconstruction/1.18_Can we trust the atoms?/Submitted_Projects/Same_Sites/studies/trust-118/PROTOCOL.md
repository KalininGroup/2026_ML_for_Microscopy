# Protocol · per-pair trust decisions

16 December 2026 · Same Sites 3d49281 · Private · Written before any score in this folder was computed

## Status of the evidence

Exploratory. Earlier studies in this repo ([pairs/study](../pairs/study), [neighbours](../neighbours), [identity](../identity), [benchmark/study](../benchmark/study)) already scored every cohort used here, and four pair-ranking attempts missed their thresholds against plain confidence. No cohort is untouched. A pass here supports a frozen test on new data and nothing more. The other session's draft in [fallback](../fallback) asks a related question and is left as it is.

## The decision

After enhancement a raw site can disappear. If it was a real column, a spacing was lost and the raw value should be kept or the frame re-acquired. If it was noise, dropping it was correct. The tool makes that call for each raw nearest-neighbour pair without seeing any reference.

| Case | Decision |
|---|---|
| Both endpoints link to an enhanced site: mutual nearest neighbours within 1 px | Trust the enhanced spacing |
| As above, and the user declares a shared Ti–O column displacement inside the simulated regime | Apply bias bound |
| An endpoint has no enhanced site, and the score says it was a real column | Re-acquire or soften the enhancement. The raw spacing is reported as a fallback |
| An endpoint has no enhanced site, and the score says it was not | Reject the pair |
| Raw endpoints within 1 px of each other | Reject the pair |

## Bias bound, fixed before any Ti-only thermal gain was read

The bound comes from the [thermal study](../physics-118/PREREGISTRATION_118_PHYSICS.md) and only from thicknesses that pass its gates.

- **No single factor.** The static additivity rule failed, so one apparent shift maps to a range of true shifts. The user states what oxygen does: it follows the cation (whole-column gain), it stays (Ti-only gains at 5, 10 and 20 pm), or unknown (those plus the opposed case).
- **No interpolation.** Gain swings between neighbouring simulated thicknesses. The bound takes the lowest and highest interval ends over every simulated plane inside the user's stated thickness range.
- **True shift range** = apparent shift divided by the highest gain, to apparent shift divided by the lowest.
- **Same readout only.** The gains were read with the archived Gaussian fit at 15.625 pm per pixel. A displacement from another locator or pixel size is marked uncalibrated.
- **Same regime only.** SrTiO₃-type Ti–O column down [001], 200 kV, 22 mrad, 60 to 110 mrad, 3.1 to 25 nm. Anything else is uncalibrated. This is a model bound. It is not a measured correction.

## Finder and inputs

The starter finder, unchanged, called as in the archived study: `predict(image, 0, 4, 0.25)` and `predict(image, 1, 4, 0.25)`. On images from dev, experimental and Wei these calls reproduce the saved raw and smoothed sites and confidences exactly. It runs on CPU with no weights, so the tool works offline. Saved U-Net sites are scored as a secondary detector where they exist. Data come from `identity/inputs`, read only.

## Signals, all reference-blind

For each raw endpoint:

1. **Confidence**: the starter's saved value.
2. **Cutoff margin**: the largest value within 2 px of the raw site in the map the finder thresholded for the enhanced call, minus the 0.25 threshold.
3. **Neighbour disagreement**: the absolute difference between the site's nearest raw distance and the image's median nearest raw distance, divided by that median.
4. **Count difference**: raw count minus enhanced count, divided by raw count. One value per image, so it can only rank between the noise variants of a parent.

A pair takes the weaker endpoint: lowest confidence, lowest margin, largest disagreement.

## Method and baselines

- **Method**: logistic regression on the four pair signals, standardised, fitted with a fixed ridge of 1.0 by Newton steps in NumPy. No tuning.
- **Baselines**: each signal alone, with its sign fixed on the training groups: (a) confidence, (b) count difference, (c) neighbour disagreement, (d) cutoff margin.
- **Seeded shuffle** of the method's scores within each image, as a floor.

## Data and split

Candidates are raw pairs with at least one endpoint unlinked after enhancement. A candidate is **real** when both raw endpoints match reference sites within 2 px under the saved assignment and those two reference sites are nearest neighbours in the reference.

- **Fit**: the 96 dev parents, split by parent into two halves with seed 118. Signs, scaling and weights come from the first half. The second half is a check that fitting worked.
- **Held out**: the 404 synthetic parents. This is the primary test. They are other parents from the same generator.
- **Transfer, reported separately**: Wei (64 label groups), the ten experimental frames, Sm-BFO (5 groups). The blur set is one scene and is shown as a count only.

## Metric

The tool reviews a fixed budget: within each parent, pooled over its images, the top half of candidates by score are called real (floor of half). Ties are broken by a permutation drawn once with seed 118. Parents with fewer than two candidates are skipped and counted.

- **Primary**: real spacings recovered per 100 calls, averaged over parents with equal weight.
- **Microscopy check**: for recovered pairs, the absolute error of the raw fallback spacing in pixels, and in picometres where the pixel size is recorded. Coverage is reported as measurable reference spacings under enhanced only, raw only and the tool.
- Pooled counts are shown beside every group average.
- A site unlinked at 1 px can still match its reference at 2 px after enhancement. The report gives how many real candidates were lost under the 2 px rule, so recovery is not overstated.

## Rule

The method is called better than a baseline only if its primary score on the held-out parents exceeds that baseline by at least 3 points and the lower end of a 95% interval from 2,000 parent resamples is above zero. **Superiority is claimed only if this holds against all four baselines.** A sign reversal on Wei against any baseline is reported in the same sentence as the result. If the rule fails, the tool is described as a decision aid whose ranking is no better than the best single signal, and that signal is named.

A cohort with fewer than 200 real candidates is reported as underpowered.

## Order

`signals.py` writes the signal files for every cohort without opening a reference, and their hashes are sealed. `evaluate.py` then opens the references, fits on the first dev half and scores the rest. Dev and synthetic parent identifiers must be disjoint.
