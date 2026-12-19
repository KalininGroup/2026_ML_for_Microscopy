# v15 plan: ten times more training episodes for the RL stop rules

Written before any v15 run or number. Post-hoc like v2–v14.

## Why

Every stop rule is fitted and selected on the fold's cross-specimen training rows: models
trained on one training specimen measuring the other one's **4 starter regions**, so 8
episodes per fold. v14's best hybrid (pool+BN16 with HYB) beat the v5 pool on every test but
lost the selection on 4 wrong stops among those few episodes. RL is data-hungry and the
selection is noisy, so v15 gives both more episodes without touching the held-out specimen.

## New data (GPU, `hprc/run_v15_cx.slurm`, `evaluate_v3.py --cs-extras`)

The same cross-specimen calibration models also measure the other training specimen's extra
acquisitions (other microscopes and voltages, crop variant, about 45 per specimen):
`crossfit_extras.csv`. Per fold about 90 more training episodes, all measured by a model that
never saw that specimen. The held-out specimen's extras stay test-only. Runs: the five v5
arms, seeds 0–4 (arm B also records the BatchNorm-adapted reading, `--bn-adapt 16`), and B and
E seeds 5–9 for the replication. The flag is off by default; without it nothing changes.

## Candidates (8 = 2 measurement sets × 4 stop rules), v15 runs

Measurement sets: **pool** (the v5 arms, new runs) and **pool+BN16** (B read with BatchNorm
adaptation).

| Stop rule | Accept / abstain critic | Which view to buy | Episodes used |
|---|---|---|---|
| **DP** (v5) | model-based (error model with τ) | exact dynamic program | starter only |
| **HYB** (v14) | model-based | fitted Q-iteration continuation | starter only |
| **HYBx** | model-based (starter fit, unchanged) | fitted Q-iteration continuation | starter + extras |
| **RLx** | model-free logistic critic (v13 RL2) | fitted Q-iteration continuation | starter + extras |

The model-based critic keeps its starter-only fit in every rule, so the bias safety net is v5's;
RL settings (C = 1, α = 1, features log(tol/u) and the drift) and λ = 0.01 as in v13/v14.

## Selection, tests, adoption

Selection: the training-row loss (1 per wrong stop, 0.2 per abstention, three tolerances,
fitted on the other training specimen) now over **all** cross-specimen episodes, starter and
extras. The lowest wins; it must beat pool DP by more than 0.2, otherwise the pool stays.

Plumbing check: arm B is bit-reproducible, so the plain B held-out fractions of the v15 runs
must equal the v4 B runs'; C, D and E retrain with drift (v8), so pool DP on the v15 runs is
the second reference.

Tests: held-out 12 regions, other-microscope test (crop variant, 125), 5 / 7.5 / 10 pp;
replication with B and E seeds 5–9. The pick replaces the v5 pool only if, against both the
v5 pool and pool DP on the v15 runs, it makes no more wrong stops at every tolerance on the
held-out regions, the other microscopes and the replication, and accepts more held-out
regions in total (main test).

Code: `combine_v15.py`; outputs in `results_v15/`.
