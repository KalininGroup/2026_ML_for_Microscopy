# Final evaluation, run once

Produced by `run_final.py` on 17 Dec 2026 (started 16:59 UTC), with the method frozen. `record.json` holds the SHA-256 of every code and weight file used, and the validation check run before any test image was opened (F1 0.997 on validation; it must be ≥ 0.95).

| Folder | Set | Images |
|---|---|---:|
| `experimental_test/` | ParticleLocSeg experimental images | 10 |
| `ladder_test/` | ParticleLocSeg `ladder` test split | 4848 |
| `wei_test/` | Wei benchmark, raw experimental images (official exclusions applied) | 94 |

Each folder has the tables (`table_scores.csv`, `table_coverage.csv`, `table_by_noise.csv`, `table_flags.csv`, `table_change.csv`, and for Wei `table_error_nm.csv` and `table_strata.csv`), the figures, and the official scorer's `summary.json` and `selective.csv` for raw, Gaussian and AtomDuo (`ours`). Our predictions in the challenge format are in `submissions/predictions/`.
