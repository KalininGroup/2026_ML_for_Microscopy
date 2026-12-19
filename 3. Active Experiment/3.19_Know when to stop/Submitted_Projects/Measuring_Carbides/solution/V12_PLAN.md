# v12 plan: a more varied pool (add the v11 B variants)

Written before any v12 number. Post-hoc like v2–v11; CPU only, from saved runs.

## Question

v5's main lesson was that pooling models that fail differently makes the pool's
disagreement honest. v11 produced two B variants that fail differently from B: B-shift
(B trained with the shift pack; fewest wrong stops of any B on other microscopes in the
main test) and B-BN16 (B read with test-time BatchNorm adaptation; the most accurate B on
the 12 regions). v11 only tested replacing B by B-shift. Does adding them to the 25-model
pool, keeping B, help?

## Candidates (the v4 decision layer on each pool, λ = 0.01)

| Candidate | Runs (seeds 0–4) |
|---|---|
| **pool** (v5, reference) | B, C, D, E, F |
| **pool+Bshift** (30) | the pool and B-shift (`results_v11/runs`) |
| **pool+BN16** (30) | the pool and B read as `fraction_bn16` (`results_v8/runs/v8bn_B_s*`) |
| **pool+both** (35) | the pool, B-shift and B-BN16 |

Selection: the training-row loss of v6–v11. The lowest wins; it must beat the pool by
more than 0.2, otherwise the pool stays. The pool's numbers must reproduce v5's (3 / 4 / 6
accepted, 0 wrong; other microscopes 46 / 0, 29 / 1, 18 / 0) or nothing is reported until
the code is fixed.

## Tests and adoption

Held-out 12 regions and the other-microscope test (crop variant, 125), 5 / 7.5 / 10 pp,
fixed-view-set MAE. Replication with seeds 5–9 for B, B-shift, B-BN16 and E (C, D, F
seeds 0–4), nothing re-selected. The pick replaces the v5 pool only if it makes no more
wrong stops than the pool at every tolerance on the held-out regions, the other
microscopes and the replication, and accepts more held-out regions in total (main test).

Code: `combine_v12.py`; outputs in `results_v12/`.
