# Protocol: a label-free cutoff rule on images never scored before

Rohitdutt Pujari · challenge 1.18 · hashed in `protocol.lock.json` before any new image was scored

## Question

Does a cutoff rule that needs no labels measure more reference spacings than the starter as shipped, without lower detection F1 and without worse spacing error?

## The rule under test

The starter scales the raw image to its 1st and 99th percentiles, filters with a Gaussian of 1 px and keeps peaks above 0.25, at a minimum distance of 4 px. Filtering first gives the same detections as the starter at an equivalent cutoff `t_eq` that is computed from the image alone (`studies/rule-118`, `studies/equivalence-118`).

The rule runs the starter's own smoothing pipeline at the cutoff `min(0.25, t_eq)`. When `t_eq` is not finite or is not above zero, it uses 0.25. It has no free parameter and nothing is fitted.

## Data

The 10,000 procedural images of `dataset.pkl` in the ParticleLocSeg record (doi:10.5281/zenodo.10887716, CC BY 4.0, MD5 pinned by the starter). No study in this repository has run a detector on them. Their columns have known positions. Each image is its own scene, so the image is the unit.

Before this protocol was hashed the file was opened once to read its keys, array shapes, the column names of the first table and a high-pass noise estimate on six images. No detector was run on it.

An image is left out if its reference coordinates equal those of a scene in the ladder set used by earlier studies, or if it has fewer than two reference columns. The number left out is reported.

These images come from the same generator as the ladder set. A result here says nothing by itself about experimental images.

## Arms

| Arm | Definition |
|---|---|
| raw | starter, no filter, cutoff 0.25 |
| starter | starter, Gaussian 1 px, cutoff 0.25 (as shipped) |
| first | Gaussian 1 px applied first, then starter with no filter, cutoff 0.25 |
| tuned | starter, Gaussian 1 px, at the cutoff from {0.10, 0.15, 0.20, 0.25, 0.30} with the highest pooled F1 on the 1,152 development images, frozen in `pilot.json` |
| rule | starter, Gaussian 1 px, cutoff `min(0.25, t_eq)` |

The development images were used throughout the earlier studies and serve only to fix the tuned cutoff and to test the code.

## Scoring

Matching and F1 are the starter's, with a 2 px radius. Reference spacings are nearest-neighbour pairs of reference columns, as in `studies/denoisers-118/score.py`. A spacing is measurable when both of its columns are matched. Its error is the absolute difference between detected and reference length.

- D1: measurable share of all reference spacings, rule minus starter, in percentage points.
- D2: pooled F1, rule minus starter.
- D3: mean spacing error on spacings measurable in both, rule minus starter, in pixels.

Intervals are 95% percentile intervals from 10,000 resamples of images with replacement, seed 118.

## Decision rule

The rule is said to beat the starter as shipped only if all three hold:

1. D1 is at least 1.0 point and its lower limit is above zero.
2. The lower limit of D2 is at least −0.002.
3. The upper limit of D3 is at most 0.02 px.

Otherwise it failed. One attempt. No change of rule, arms, thresholds or data after the lock, and no second run with other settings.

## What is already known and how the margin was chosen

On the ladder test set, scored in `studies/denoisers-118`, filtering first measured 188,323 of 212,064 reference spacings against 185,249 for the starter (1.45 points more), with F1 0.959 against 0.956, and `t_eq` had a median of 0.20. The 1.0 point margin was chosen knowing this. The new images may have another noise distribution, and the test can fail.

## Reported without a verdict

- The rule against raw, first and tuned, with the same three differences.
- Missing and extra detections per arm.
- The share of images where `t_eq` is below 0.25, and results in thirds of the images ordered by the mean of the `Noise_Value` column of each image's table, if that column is numeric.
- The same arms on the ten experimental frames, the Wei images and the development images, all scored before, as agreement or as known-position results that are not new.

A lowered fixed cutoff is the plain alternative to the rule. If tuned does as well or better, the README says so. The rule's claim is that it needs no labels to set.

## Files

`prepare.py` converts the source file to arrays outside the repository and writes the reference coordinates and index here. `pilot.py` fixes the tuned cutoff. `detect.py` opens no reference. `score.py` opens the references and writes `results.json`. `verify.py` rebuilds the results from the saved detections.
