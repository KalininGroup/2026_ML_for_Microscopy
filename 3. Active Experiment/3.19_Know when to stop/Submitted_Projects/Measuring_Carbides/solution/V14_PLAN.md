# v14 plan: every measurement set × reinforcement-learning hybrids

Written before any v14 number. Post-hoc like v2–v13; CPU only, saved runs.

## Why hybrids

v13 showed the model-free RL stop rule accepts twice as many of the 12 regions but stops
wrongly on AsCast: its critic has no specimen-bias term. v14 keeps the model-based critic
(the error model with the shared-specimen bias τ) in the decision and lets RL contribute
where it can, on four measurement sets.

## Candidates (16 = 4 measurement sets × 4 stop rules)

Measurement sets: **v4 B** (5 models), **v5 pool** (25), **v12 pool+Bshift** (30),
**v12 pool+BN16** (30, B read with BatchNorm adaptation).

| Stop rule | Accept / abstain critic | Which view to buy |
|---|---|---|
| **DP** (v4/v5) | model-based p_good (error model with τ) | exact dynamic program, model-based transitions |
| **RL** (v13 RL2) | model-free logistic critic on log(tol/u), drift | fitted Q-iteration (ridge continuation) |
| **MIX** | ½ model-based p_good + ½ model-free critic (v13 RL1, log(tol/u)) | exact dynamic program on the mixed critic |
| **HYB** | model-based p_good | fitted Q-iteration continuation on log(tol/u), drift, with model-based terminal values |

Everything else (λ = 0.01, accept if p ≥ 0.8, losses 1 / 0.2, training rows, critic settings
C = 1 and α = 1) as v5 and v13; nothing is tuned. The v5 pool with DP must reproduce v5.

Hypothesis, stated now: rules whose accept decision keeps the bias term (DP, HYB) stay safe;
MIX can accept where τ caps the model-based p_good (Q980_9h_AC at 5 pp) but may inherit some
model-free overconfidence; RL alone stops wrongly on AsCast as in v13.

## Selection, tests, adoption

Selection: the training-row loss of v6–v13 over all 16. The lowest wins; it must beat the v5
pool (DP) by more than 0.2, otherwise the pool stays. With 16 candidates the chance that one
passes the tests by luck is higher than before, so every candidate is reported.

Tests: held-out 12 regions, other-microscope test (crop variant, 125), 5 / 7.5 / 10 pp.
Replication: B, B-shift, B-BN16 and E seeds 5–9, nothing re-selected. The pick replaces the
v5 pool only if it makes no more wrong stops than the pool at every tolerance on the held-out
regions, the other microscopes and the replication, and accepts more held-out regions in
total (main test).

Code: `combine_v14.py`; outputs in `results_v14/`.
