# Design, safeguards and interpretation

## What we fixed, and when

|Record|Scope|Role in the decision|
|---|---|---|
|[Local protocol](protocol.md) and [partition](groups.json), commit `a84017a0`|Detector, scores, model, 2 px matcher, timing, 50% image and 90% point coverage, paired scene intervals, external checks|Only the specified pilot and test image criteria can support adoption|
|[Supplementary uncertainty plan](../supplement/SECONDARY.md)|Recorded after seeing the pilot tie and before inspecting the synthetic test outcome|Exploratory point intervals only|
|[Diagnostics](../supplement/diagnostics.py) and [screen](../supplement/screen.py)|Retained-set overlap, within-index ranking, peak neighborhoods and reference transitions|Post hoc investigation of failure mechanisms|
|[Paired enhancement extension](../supplement/contrast.md), commit `fec8df2c`|Added after the primary synthetic ranking, before computing new smoothed outcomes on all test and Wei fields|Descriptive cross-cohort contrast only|

This is a new, independently executable run. Historic work had inspected the ten ParticleLocSeg experimental images, and a previous synthetic comparison was unfavorable to stability. Its full scene manifest was unavailable. No historical count was inserted into this evaluation. The reserved test groups were untouched for fitting or model choices within this run. The available evidence cannot rule out every earlier exposure outside this analysis. The early protocol is a local audit trail. It is not a public preregistration.

### Separation of information

We used no learned detector, pretrained weights or experimental training data. The only fit used 540 synthetic views from 45 development scenes. It produced 41,882 training detections, of which 31,171 matched and 10,711 did not. The test excluded the starter's first 30 shared examples from the source archive. We preserved the official group split on the rest. [Integrity checks](../results/pilot/integrity.json) found 5,640 distinct input arrays and 470 distinct coordinate sets with no cross-split collisions. The 42 pilot groups and 383 reserved test groups were disjoint from the fit.

When scoring, a field is processed independently of its labels, other views and other fields. All detection coordinates stay fixed for the five raw scoring rules. A threshold on coverage selects an image subset in a particular batch. Such a cutoff is not a calibrated probability of safety for a single future image.

## How a point becomes a review score

The official image model scales intensities using the 1st and 99th percentiles. Local maxima in a 9 × 9 window must clear the fixed relative threshold and suppression rule. The raw confidence score uses prominence and estimated noise. Image confidence is the median of column scores. See the [actual detector](../vendor/starter/src/atoms_challenge/baseline.py) and [metric implementation](../vendor/starter/src/atoms_challenge/metrics.py).

For the separate stability control we re-detect after eight independent Gaussian perturbations. Four use 2% and four use 4% of the percentile span. A deterministic seed is derived from each image ID. We match predictions back to the original set within 2 px. Column scores are survival frequencies. Image scores average the eight Dice overlaps.

All learned arms use the same target, standardization, L2 regularization, optimizer and sample weighting. Every image with detections has equal total training weight. We standardize with those weights and fit logistic regression with C = 0.05, tolerance 10⁻⁸ and at most 1,000 L-BFGS iterations. Predictions reproduce the [saved coefficients](../results/pilot/readout.json) using a sigmoid. Larger scores rank first. We average per-detection scores for each learned image score. An empty image has score zero.

|Readout|Inputs|Dimension|
|---|---|---:|
|Fitted confidence|Official point and image confidence|2|
|Plain patches|Above, plus mean, standard deviation and occupancy at 0.25, 0.50 and 0.75 for five square rings|27|
|PixelFlow|Above, plus live fractions for four inner rings after one cellular step at each threshold|39|

The patch is a reflected, clipped 9 × 9 neighborhood centered at the nearest integer to the detector coordinate. The ablation removes only the 12 evolved features. The [implementation](../study/model.py) calls the frozen CPU PixelFlow reservoir, with tile input, one channel, no noise and seed 118. One step only depends on the immediate neighborhood. Inner rings cannot acquire information across the periodic boundary in that step.

## Two units of analysis

- **Field ranking.** Sort descending by image score, then ascending by ID. Keep the ceiling of the desired fraction. An image fails when its own F1 is below 0.8. The primary contrast is the *count* of retained failures at 50%, PixelFlow minus starter. A false warning is a rejected field with F1 at least 0.8. Reliable yield divides retained successes by all fields. A low risk among retained fields can coexist with many discarded successes.
- **Point ranking.** Sort descending by point score, then by image ID and row. Inspect the bottom floor(N/10). The number of flagged, originally unmatched peaks is the useful-alert count. The other flags are false alerts. Keep the original one-to-one assignment, without rematching. The count excludes missed reference columns with no prediction. The point budget is independent of the image budget.

Pooled F1 = 2 TP / (2 TP + FP + FN). The error for one match is its Euclidean distance in pixels. We divide the sum of those distances by the number of matches. Image-level averages of distances or F1 would produce different statistics. A field without pairs has no mean matched error.

The [4,000 paired resamples](../study/analysis.py) use NumPy PCG64 seed 1182026, drawing whole group IDs with replacement. Each resample includes every sibling view with the sampled group multiplicity. We rerank and recompute the cutoff in every resample, including partial ties. The percentile intervals describe group sampling with a fixed fitted model. They omit uncertainty from refitting, the reference annotations and choice of acquisition conditions.

## How to read the negative result

The pilot retained failure counts were 47 for starter, 1 for stability, 39 for fitted confidence, 0 for patches and 0 for PixelFlow, out of 252 retained images. The follow-up ran in the same form regardless of pilot direction. Strict superiority over plain patches failed on both splits. On the reserved test, only 2,277 of the 2,298 fields retained by each patch model overlapped. The same four failures appeared in both subsets. The 95% paired range for their pooled F1 difference was approximately −0.000025 to +0.000443. The cheaper patch model is an informative comparator. It was never the prespecified candidate.

The 12 noise indices are highly predictive of difficulty. Pooled selection can favor whole conditions. At equal half-coverage **within each scene**, the candidate kept 16 failures and the starter kept 268. Half-coverage **within each index** instead gives 444 versus 707 (192 views per index). These are different questions. Neither analysis is used to change the decision.

### Measurement transfer

A 2 px tolerance corresponds to 5.4 to 87.64 pm across the archived Wei calibrations, a more than sixteen-fold range. A Gaussian with σ = 1 px also spans different physical scales. [Per-field calibration](../extra/wei/calibration.csv) and [25 material-orientation strata](../extra/wei/strata.csv) accompany the pooled pixel results. Errors in nm are reported only on individual calibrated fields. There is no conversion from the experimental ParticleLocSeg images to physical units in this study.

We matched the HDF5 raw arrays and coordinates back to their records, verified the pm-to-nm conversion and excluded the starter's repeated raw records 0145–0154. We did not substitute enhanced images from another HDF5 group. A visual check of the raw overlays helps detect gross coordinate mistakes. Neither this check nor repeated labels certify atomic positions. Material, contrast, scales and missing annotations can all affect matching.

An experimental follow-up would require new specimens with independent annotations, scale-matched localization rules established on development data and a user-defined cost for missing a region. This repository reports the evidence from the current benchmark.
