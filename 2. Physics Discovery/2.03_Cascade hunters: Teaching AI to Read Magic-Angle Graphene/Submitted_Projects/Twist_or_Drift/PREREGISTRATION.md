# Pre-declared evaluation protocol (recorded 2026-12-17 13:33 UTC, before the sim-hold run)

Scored task: Cascade Hunters task 2 (identify theta, eps, w0/w1). Metric: official `cascade_hunters.score`
(weighted near-hit rate, easy:medium:hard = 1:2:3).

## Data splits
| split | source | size | use |
|---|---|---|---|
| `sim-tune` | public generator (`params_for` + `make_pseudo`, as in `_pseudo_set.py`), base seed **7001** | 8 per level x profile = 96 | choose temperature / decision rule / ablation settings |
| `sim-hold` | same generator, base seed **9001**, generated once and not used for any choice | 20 per level x profile = 240 | headline synthetic estimate, paired comparisons |
| `dev` | official 60 labelled pseudo-experiments | 60 | audit only (no tuning); reported with its small-n caveat |
| `test` | official 240 unlabelled | 240 | predictions only, after freezing |

Cascades in the simulations are drawn uniformly from the 86 IPT names (as the public generator does); levels and
profiles are balanced. Per-sample seeds are derived from `numpy.random.SeedSequence(base).spawn(...)`, so they are
new and independent of the organisers' secret seed. Nothing is inferred from test IDs, file order or seeds.

## Methods compared (same inputs, same candidate library, same compute class)
1. Official Baseline (correlation matcher, nominal calibration).
2. Physics fit (this work): forward-model fit of all 86 cascades with instrument nuisances, profile-wise priors.
3. Variants / ablations: without gate-map search, without shifts, without background, with/without
   near-hit decision rule.

## Statistics
Paired per-sample comparison on sim-hold (same samples for every method); 95 % bootstrap CI of the difference in
weighted near-hit rate resampling samples within level (10 000 resamples, seed 0). Each simulated pseudo-experiment
is one draw of instrument nuisances on a library cascade, not an independent device; the cascade library is closed,
so no claim about unknown physics is made.

## Freeze
The predictor configuration is frozen (hash recorded in STATE.md) before test inference; test predictions are made
once with the frozen configuration.
