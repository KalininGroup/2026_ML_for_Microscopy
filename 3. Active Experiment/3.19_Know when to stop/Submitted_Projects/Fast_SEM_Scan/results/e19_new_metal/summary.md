# E19: the frozen models on new metal (Guitar and Nayak, Zenodo 17952701 and 17722651)

Choices fixed before any image was chosen: `logs/e19_choices_before_run.md`. Reference labels: Chenxuan_Zhang; 5 images (not labelled, not read: img7, img6, img8). Only slow scans exist, so only accept or abstain is tested.

## Verdict (fixed reading, starter-only models): **transfers**

| Condition for "transfers" | Value | Holds |
|---|---|---|
| Mean error over images, mean of the three readers, at most 5 pp | 2.25 pp | yes |
| Mean IoU at least 0.6 | 0.621 | yes |
| No wrong accept by the three-trainings rule in any reader | 0 / 0 / 0 (of 5 per reader) | yes |

"Fails safely" = does not transfer, at most one wrong accept in all (here 0).

## Every model set (mean over the three readers, range in brackets)

| Set | Error, all images (pp) | Signed (pp) | Relative error (%) | IoU | Single model error (pp) | Accepted (three trainings) | Wrong accepts | Largest accepted error (pp) | Nine models: accepted, wrong | Reading |
|---|---|---|---|---|---|---|---|---|---|---|
| starter-only | 2.25 (0.66-5.35) | +1.46 (-0.48-+4.32) | 37 (14-80) | 0.621 (0.322-0.809) | 2.48 (0.53-7.03) | 2 / 4 / 5 of 5 | 0 / 0 / 0 | 1.49 (1.33-1.59) | 2, 0 | transfers |
| E15 | 5.37 (0.50-15.03) | +5.19 (+0.09-+15.03) | 209 (13-600) | 0.642 (0.324-0.816) | 5.39 (0.41-39.63) | 0 / 5 / 5 of 5 | 0 / 0 / 0 | 0.80 (0.66-0.93) | 0, 0 | fails safely (descriptive) |
| E16 | 2.45 (0.46-5.94) | +2.38 (+0.33-+5.94) | 37 (10-85) | 0.673 (0.443-0.790) | 2.47 (0.50-8.27) | 3 / 5 / 5 of 5 | 0 / 0 / 0 | 1.67 (0.96-2.21) | 3, 0 | transfers (descriptive) |
| E17 | 1.58 (0.51-3.56) | +1.40 (+0.16-+3.49) | 33 (13-72) | 0.675 (0.440-0.810) | 1.63 (0.44-7.04) | 3 / 5 / 5 of 5 | 0 / 0 / 0 | 1.46 (0.69-2.16) | 2, 0 | transfers (descriptive) |

Readers are the three folds (trained without AsCast, Q980_0h_WC, Q980_9h_AC respectively). Without the shell in the reference (carbide only), mean error and IoU per set: starter-only 2.72 pp, 0.558; E15 6.34 pp, 0.567; E16 3.48 pp, 0.596; E17 2.53 pp, 0.596.

## Comparisons (mean over the three folds, range in brackets)

| Method | Error (pp) | IoU |
|---|---|---|
| fitted | 21.28 (16.13-26.49) | 0.197 |
| otsu | 21.40 (21.40-21.40) | 0.212 |
| training mean | 26.75 (20.78-32.27) | n/a |

## Per image, starter-only readers (three-trainings rule)

| Image | Row | Reference (%) | Reader estimates (%) | Ranges (pp) | Decisions | Errors (pp) |
|---|---|---|---|---|---|---|
| img1 | 5 | 17.46 | 14.88 / 16.33 / 18.79 | 7.82 / 3.52 / 0.70 | abstain / abstain / accept | -2.58 / -1.13 / +1.33 |
| img2 | 1 | 1.42 | 1.90 / 1.09 / 1.09 | 1.87 / 0.01 / 0.01 | accept / accept / accept | +0.48 / -0.33 / -0.33 |
| img3 | 8 | 7.73 | 29.12 / 7.93 / 8.26 | 8.09 / 1.00 / 0.04 | abstain / accept / accept | +21.39 / +0.20 / +0.53 |
| img4 | 3 | 2.79 | 4.38 / 3.22 / 3.26 | 1.70 / 0.19 / 0.03 | accept / accept / accept | +1.59 / +0.43 / +0.47 |
| img5 | 7 | 4.01 | 4.75 / 2.46 / 4.67 | 5.85 / 1.58 / 0.48 | abstain / accept / accept | +0.73 / -1.55 / +0.65 |

Wrong accepts by name (three-trainings rule; nine-model rule):
- starter-only: none; nine models: none
- E15: none; nine models: none
- E16: none; nine models: none
- E17: none; nine models: none

Crop level (four 1024 crops per image, every model): mean error per set starter-only 2.69 pp, E15 5.51 pp, E16 2.69 pp, E17 1.80 pp (`score_crops.csv`).

## Label noise

One labeller only: no label noise measured.

Files: `score_crops.csv`, `score_images.csv` (every model and image), `score_readers.csv`, `score_nine.csv`, `numbers.json`.

---
Written 2026-12-17T01:53:23-05:00 by `scripts/e19_score.py`.
