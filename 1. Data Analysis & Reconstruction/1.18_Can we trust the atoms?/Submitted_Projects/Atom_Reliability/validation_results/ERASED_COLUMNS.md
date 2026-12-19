# Erased-column test

A whole projected column is erased down to the local background, and we check
whether the method draws it back. It measures whether a method **invents a
column**, not whether it detects a single vacancy (which changes the HAADF
intensity by only about 1/*n* in a column of *n* atoms).

## `erased_columns_bench.csv`

Team bench (`reunion/banco.py` and `reunion/resultados/leaderboard.csv`,
commit `0c55044`), 15 main models. Percent of erased columns drawn back:

| Column | Meaning |
|---|---|
| `redrawn_synthetic_pct` | Synthetic validation scenes, simulated realistic noise |
| `redrawn_not_flagged_synthetic_pct` | Same, counting only redrawn columns that the raw-image check does **not** flag |
| `redrawn_real_particle_1_pct` | Unlabelled real series `particle_1` (never used for training); measured only for 7 models |

`shipped = True` marks AtomDuo (`x_huecos` in the bench), the frozen method.
Lower is better, but always read it with recall: a method that paints nothing
scores 0 %.

## `erased_columns_flags.csv`

AtomDuo on 288 synthetic erased-column tests (from
`confidence_atomduo_summary.json`, key `huecos` and `reglas`): 43 columns are
drawn back, and the table shows how many of them would still be **green**
under each candidate rule. `shipped_rule = True` is the rule used by the
method (p ≥ 0.9 and z ≥ 1): 2 of 43 stay green. The rule was fixed before the
final evaluation; the other rows are for comparison only.
