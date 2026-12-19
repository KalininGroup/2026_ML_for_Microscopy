# v9 plan: correct the calibration for the number of training specimens

Written before any v9 number was computed. Post-hoc like v2–v8: the idea comes from the
v5–v8 diagnosis (held out Q980_9h_AC, the fitted bias between specimens, 5.8 pp, caps
P(good) at 0.63 for 5 pp while the pool's estimates there are close). No held-out label
enters the correction.

## The mismatch

The decision layer (`decision_v4.py`) models a held-out estimate's error as
e = b + s·u·ε, with a bias b ~ N(0, τ²) shared by all regions of a specimen. τ is fitted on
cross-specimen rows: in each fold, a pool trained on **one** training specimen predicts
the other. The pool that is deployed on the held-out specimen is trained on **two**.

Model: each specimen j has an offset δ_j ~ N(0, τ0²), independent and exchangeable. A
model trained on the specimens in T inherits their mean offset, so its bias on a new
specimen is δ_new − mean(δ_T), with variance τ0²(1 + 1/|T|). The calibration rows
(|T| = 1) estimate τ_cal² = 2τ0²; the deployed pool (|T| = 2) has τ0²(3/2) = (3/4)·τ_cal².

## The one candidate

**pool-k**: the v5 pool (the same 25 runs, estimates, spreads and fitted posterior over τ
and s) with the bias SD in P(good) multiplied by √(3/4) ≈ 0.866. Nothing else changes:
same DP, λ = 0.01, accept at P(good) ≥ 0.8, U_MIN. The factor follows from the formula
above; it is not tuned, and no other factor is computed.

There is no training-row selection: on training rows both the calibration and the
scored models are trained on one specimen, so the correction is 1 there by construction
and the rows cannot score it. pool-k is therefore fixed in advance as the only candidate.

## Tests (held-out labels only score)

1. Main: the v5 runs (arms B–F, seeds 0–4). Held-out 12 regions and the other-microscope
   test (125 crops), 5 / 7.5 / 10 pp, exactly as in v6–v8.
2. Replication A: arms B and E seeds 5–9 (`results_v6/fresh_runs`), C, D, F seeds 0–4.
3. Replication B: the v8 runs read plainly (all five arms retrained, seeds 0–4).

The pool's numbers in the main test must reproduce v5's (3 / 4 / 6 accepted, 0 wrong;
other microscopes 46 / 0, 29 / 1, 18 / 0); otherwise the code is wrong and nothing is
reported until it is fixed.

## Adoption

pool-k replaces the v5 pool only if, in all three tests, it makes no more wrong stops than
the pool at every tolerance, on the 12 held-out regions and on the other microscopes, and
it accepts more held-out regions in total in the main test. Otherwise the pool stays and
v9 is reported as not adopted.

## Assumption check (training rows only; reported, not a gate)

The model says a calibration pair's biases cancel: the pool trained on A predicting B
and the pool trained on B predicting A should err by opposite amounts. Per fold, report
the two mean errors at BSE low + SE low and their sum. A sum far from zero means the
single-specimen models share a bias of their own (for example from having half the
training images), which this correction does not model.

Code: `decision_v4.py` (`ErrorModel(..., bias_scale=1.0)`, default unchanged) and
`combine_v9.py`. Outputs in `results_v9/`.
