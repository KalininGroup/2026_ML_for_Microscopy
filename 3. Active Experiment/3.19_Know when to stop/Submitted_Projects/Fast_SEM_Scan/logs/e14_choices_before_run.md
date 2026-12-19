# E14 (error against coverage with thresholds taken from the training specimens only; post hoc): choices fixed before any E14 number

Written 2026-12-15 15:10 EST. `results/e14_training_thresholds` does not exist and no threshold below has been computed.

## Why

The challenge author (Slack, 15 Dec) asked for an error-versus-coverage curve whose thresholds are chosen on the training specimens only. The curve in `results/e4/figure_risk_coverage.png` sorts the held-out fields by score and has one operating point, the preregistered 5 pp limit.

## What had been seen

Everything through E12: all held-out errors, predicted errors, seed ranges and the E12 sweep; also the per-field cross-fitted errors of the 24 calibration rows. So this is a description of how thresholds transfer, not a test. It changes no earlier analysis and no rule is picked from it.

## Set-up

- Fast BSE image only (`bse_low`); the choice is accept or abstain. No second image.
- Training rows of a fold: its 8 cross-fitted calibration fields (the two training specimens, each predicted by the inner model trained on the other one).
- Three scores, low = trust:
  - (a) primary: predicted error of the frozen E3 risk model (inner seed 0), outer seeds 0, 1, 2;
  - (b) D2: the same with the risk models refitted per seed, seeds 1 and 2 (seed 0 is (a));
  - (c) seed range: max - min of the three trainings' fractions, estimate = their mean (the E12 score), one result.
- Score of a training row in (a) and (b): the prediction for that field by the chosen model refitted on the other 7 rows (the chosen features are kept). In (c): the range over the three inner trainings. Held-out score: as stored in `heldout.csv`, or the range over the three outer trainings.

## Thresholds, per fold, from its 8 training rows only

- Curve: for k = 1..8, t_k = the k-th smallest training score. Held-out fields with score <= t_k are accepted. The three folds are pooled at the same k. Training coverage k/8 is the nominal coverage.
- Named operating point "training-safe": the largest t_k at which no accepted training field is more than 5 pp off. If even the smallest score belongs to a failure (ties included), the fold accepts nothing.
- For comparison, the fixed limits used before: 5 pp predicted error for (a) and (b), 2.5 pp range for (c).

## Reported, for every point

Accepted n/12, wrong accepts n/12 and of the accepted, error over accepted fields (starter `summarize()` weighting: within a specimen, then over specimens with at least one accepted field; plain mean over fields also given). All k and all seeds are reported. One figure, one table, run once. Reported whatever it shows.

## After the run (added 2026-12-15, 15:15 EST or later)

Run at 15:11:47 EST by `scripts/e14_training_thresholds.py` -> `results/e14_training_thresholds/`. A first start, seconds earlier, stopped on a wrong column name before any score or number was produced; the name was fixed and nothing else changed.

- The fixed-limit rows repeat known results (9, 9, 8 accepted and 0 wrong for the primary models; 11 accepted with 1 and 2 wrong for D2; 9 accepted and 0 wrong for the range at 2.5 pp), as they should.
- (a) primary models: no wrong accept at k = 1 to 7; at k = 8 one each on seeds 1 and 2. Training-safe: 4, 3, 3 of 12 accepted, 0 wrong.
- (b) D2: at least one wrong accept at every k on both seeds, also at the strictest threshold, because AsCast_Detail_Nital has a predicted error of 0.00 pp. Training-safe: 11 accepted with 1 wrong (seed 1), 8 accepted with 2 wrong (seed 2).
- (c) seed range: no wrong accept at k = 1 to 6 (up to 8 of 12 accepted), one at k = 7 and 8. Training-safe: 7 of 12 accepted, 0 wrong, 2.12 pp.
- Renamed from E13 to E14 after the run (file names and labels only), because another experiment, the simulated dwell time, had been committed as E13 at 15:13:45 EST. The script was run again under the new name to write the files with the new labels; every number is unchanged.
