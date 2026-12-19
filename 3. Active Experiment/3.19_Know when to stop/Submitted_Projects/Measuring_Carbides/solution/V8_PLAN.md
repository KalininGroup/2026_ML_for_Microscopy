# v8 plan (written 2026-12-17, about 11:45 CST, before any v8 run)

Post-hoc and exploratory, like v2–v7: designed after every earlier result was seen. This
file fixes the conditions, the selection rule and the adoption rule before any v8 run.
Every condition's result will be reported, whichever one is picked.

## What is already known (training rows only)

`screen_v8.py` (run before this plan; it computes no held-out or other-microscope
number) scored other ways to combine the pool's 25 fractions with the cross-validated
training-row loss of V6/V7: the median with a MAD spread (loss 11.4), an accuracy-weighted
mean of the arms (10.6) and one bias per specimen and view set (10.8), against 10.8 for
the pool. None beats the pool by more than one abstention, so none is tested further.

Per fold, two different limits remain (diagnosis from the pool's own tables):
held out AsCast, the 25 models disagree (spread 6–20 pp) and are often wrong; held out
Q980_9h_AC, their estimates are close but the specimen bias fitted from single-specimen
calibration models (5.8 pp) caps P(good) at 0.63 for 5 pp. Both are shifts between
specimens, which is what test-time normalisation adaptation is meant to absorb.

## Question

Does re-estimating every BatchNorm layer's statistics from the region's own acquired
images (no label, no other region; inside the challenge's observation replay) reduce the
error between specimens, and does the stop rule then certify more without wrong stops?

## Measurement conditions (one set of trained models, three readings)

`evaluate_v3.py --bn-adapt 0,16` trains exactly as before and records, for every
measured view set, the usual fraction plus two adapted ones from the same model:

- **plain**: the usual prediction (running BatchNorm statistics from training).
- **BN-full** (prior 0): each BatchNorm layer normalises with the mean and variance of its
  input for this image (4 flips predicted separately, as before).
- **BN-16** (prior 16): mean and variance = (16 × running + 1 × image) / 17
  (prior-weighted statistics, Schneider et al., NeurIPS 2020). 16 is fixed here, untuned.

Adapted fractions are recorded for the rows the decision layer uses: cross-specimen
training rows, held-out regions and the crop variant of the other-microscope test.
The ViT arm (E) has LayerNorm in its encoder; only its decoder's BatchNorm adapts.

## Runs (Grace)

Arms B, C, D, E, F (v5 settings), seeds 0–4, with `--bn-adapt 0,16` (25 runs), plus
arms B and E seeds 5–9 for the replication (10 runs): `hprc/run_v8_bn.slurm`.

## Candidates (all are 25-model pools: B, C, D, E, F × 5 seeds)

1. **pool-plain** (the new runs' plain reading; reference and default)
2. **pool-BN-full**
3. **pool-BN-16**

The submitted v5 pool (earlier runs) is reported as a reference.

## Selection rule (training rows only), as in v6 and v7

Cross-validated training-row loss (1 per wrong stop + 0.2 per abstention over 5, 7.5 and
10 pp; error model fitted on the other training specimen). The lowest is the v8 pick; it
must beat pool-plain by more than 0.2, otherwise the pick is pool-plain. Ties go to the
lower number. Decision layer `decision_v4.py` unchanged (S_TAU 4, A/W 0.2, U_MIN 0.5,
λ = 0.01; other microscopes: only recorded views can be bought).

## Reporting

Every candidate and the v5 pool: training-row loss; 12 held-out regions (accepted, wrong,
accepted MAE, cost at 5, 7.5, 10 pp; fixed view-set MAE); the instrument test (125
acquisitions, without and with the 2–98 % guard; headline without). Replication: arms B
and E seeds 5–9 replace seeds 0–4 in every candidate; nothing re-selected. If the runs
have not finished by 18:00 CST on 2026-12-17, the missing part is reported as not done.

## Adoption rule

The v5 pool stays the recommended method unless the v8 pick, at every tolerance, makes no
more wrong stops than both the v5 pool and pool-plain on the 12 held-out regions, on the
instrument test and in the replication, and accepts more held-out regions in total over
the three tolerances than both (if equal: more on the instrument test). No prior, weight,
threshold or rule above changes after the first v8 number.
