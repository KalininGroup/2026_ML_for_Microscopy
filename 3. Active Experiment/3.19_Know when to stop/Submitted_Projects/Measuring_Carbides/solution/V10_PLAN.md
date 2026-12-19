# v10 plan: read the fraction from the probabilities instead of the thresholded mask

Written before any v10 run. Post-hoc like v2–v9: the idea comes from the v5–v9 diagnosis
(held out AsCast, the pool's models disagree by 6–20 pp and err by up to 25 pp).

## Question

Every model reads a view set's carbide fraction as the share of pixels whose
TTA-averaged probability exceeds 0.5 (the **plain** reading). Under specimen shift,
large areas sit near 0.5, so the threshold turns small probability differences into
large fraction swings, between models and against the truth. The **soft** reading,
mean(p), is the fraction the model expects from its own per-pixel probabilities. Arms
D and F are already trained on it: their area-fraction loss term compares the soft
fraction with the reference, but they are scored with the threshold. Does the soft
reading make the pool's estimates and spreads more reliable on a new specimen?

## Conditions (same trained models)

`evaluate_v3.py --alt-soft` records `fraction_soft = mean(p)` next to the usual fraction,
from the same prediction (no extra forward pass), for the cross-specimen calibration
rows, the 12 held-out regions and the other-microscope crops. Nothing else changes: same
arms, seeds, training, TTA, novelty, tables.

## Runs

`hprc/run_v10_soft.slurm`: arms B, C, D, E, F × seeds 0–4 (25 runs) and arms B and E ×
seeds 5–9 (10 runs, replication), the v5 arm settings. The plain reading of these runs is
another fresh retrain of the v5 pool (v8 showed that arms C, D and E do not retrain
bit-identically).

## Candidates, selection, tests

- **pool-plain** (default) and **pool-soft**: the 25 runs read either way; the decision
  layer, DP, λ = 0.01 and thresholds as in v5.
- Selection: the training-row loss of v6–v8 (1 per wrong stop, 0.2 per abstention, three
  tolerances, fitted on the other training specimen). pool-soft is picked only if its loss
  is lower than pool-plain's by more than 0.2.
- Held-out 12 regions and the other-microscope test (crop variant, 125), 5 / 7.5 / 10 pp;
  fixed-view-set MAE. The v5 pool is the reference.
- Replication: arms B and E seeds 5–9 with C, D, F seeds 0–4, nothing re-selected.

## Adoption

The pick replaces the v5 pool only if it makes no more wrong stops than both the v5 pool
and pool-plain at every tolerance on the held-out regions, the other microscopes and the
replication, and accepts more held-out regions in total than both. Otherwise the pool
stays. Cutoff: 17:00 CST; runs not finished by then are reported as missing.

Code: `v2_unet.py` (`ALT_SOFT`, off by default), `evaluate_v3.py --alt-soft`,
`combine_v10.py`. Outputs in `results_v10/`.
