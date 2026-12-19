# Protocol · do other denoisers keep the measurements?

16 December 2026 · Same Sites 6ae30d9 · Private · Written before any detection in this folder was scored

The [challenge](https://github.com/DL4EM/michack3-trustworthy-atoms) asks whether enhancement improves measurements and suggests comparing denoisers. The archived study tested one, a Gaussian with σ = 1 px. This adds two more through the same fixed finder. It is an addition to the archived record and changes none of it.

## Status of the evidence

The raw and Gaussian results on every cohort are known from earlier studies. The median and Wiener arms have not been run on any cohort. Settings are fixed here and nothing is tuned, so no data are used for selection. The ten experimental frames are evaluation only.

## Arms

All arms end in the unchanged starter finder with `min_distance = 4` and `threshold = 0.25`.

| Arm | Call |
|---|---|
| raw | `predict(x, 0, 4, 0.25)` |
| gauss, archived | `predict(x, 1, 4, 0.25)`. The finder scales the raw image, then filters |
| gauss, filtered first | `predict(gaussian_filter(x, 1), 0, 4, 0.25)`. Control for the order of scaling and filtering |
| median | `predict(median_filter(x, size=3), 0, 4, 0.25)` |
| wiener | `predict(scipy.signal.wiener(x, 5), 0, 4, 0.25)` |

New arms scale after filtering, so the 0.25 cutoff sits at a different level than in the archived arm. The control arm measures that effect. Median and Wiener are compared with the control arm, and the archived arm is shown beside it.

If a filter returns a non-finite value or the finder raises, the image counts as zero detections. No image is dropped.

## Scoring

Matching is the repo's `benchmark/study/matching.match` at 2 px, which wraps the official scorer. Before anything else:

- raw and archived-Gaussian assignments must equal the saved `starter-assign.npz` on dev and on the ten frames;
- the ten frames must give 482 raw and 455 Gaussian measurable spacings, 450 shared, 32 lost, 5 gained, and mean errors of 0.374 and 0.222 px on the shared pairs.

If either check fails, nothing is reported until it is explained.

Per arm at full coverage: precision, recall, F1, reliable yield (images with F1 ≥ 0.8), missing and extra columns, mean position error of matched columns. Then for spacings, with reference nearest-neighbour pairs counted once: measurable count, lost and gained against raw, and mean absolute spacing error on the pairs measurable in every arm. Each arm's own measurable count is shown beside it.

Confidence is not compared across arms. The starter's noise estimate comes from the image it is given, so filtering inflates it.

## Cohorts

- **Primary**: the 404 held-out synthetic parents (4,848 images). Intervals come from 2,000 resamples of parents.
- **Transfer, reported separately**: the ten experimental frames and Wei (94 images, 64 label groups, resampled by group).

Dev is used only for the assignment check.

## Rule

On the primary cohort, a denoiser **keeps measurements better than Gaussian** if both hold against the control arm:

1. it has more measurable spacings per parent, with the 95% interval of the difference above zero;
2. its spacing error on pairs measurable in both is not worse: the upper end of the 95% interval of the difference is at most +0.02 px.

The same two tests against raw say whether an arm is worth using at all. A reversal on the ten frames or on Wei is reported in the same sentence. Starter finder only: the U-Net weights are not in the repo.

## Order

`detect.py` writes detections for every arm and cohort from images only, and their hashes are sealed. `score.py` then opens the references.
