| Method | Seed used by benchmark | MAE at that seed (pp) | Min | Median | Max | Different outcomes in 20 seeds | Exact average over all random picks |
|---|---|---|---|---|---|---|---|
| Starter fitted threshold | 17 | 19.48 | 19.26 | 19.85 | 21.77 | 5 | 20.52 |
| Starter Otsu | 17 | 14.43 | 14.43 | 14.56 | 15.62 | 5 | 15.04 |

Random-upgrade MAE (pp) for seeds 0-19, per method:

- Starter fitted threshold: 21.18, 19.26, 21.18, 19.48, 19.48, 19.48, 19.26, 21.18, 19.48, 19.26, 19.48, 19.85, 21.77, 21.18, 19.85, 21.18, 21.77, 19.48, 21.18, 21.77
- Starter Otsu: 15.62, 14.56, 15.62, 14.43, 14.43, 14.43, 14.56, 15.62, 14.43, 14.56, 14.43, 14.46, 15.51, 15.62, 14.46, 15.62, 15.51, 14.43, 15.62, 15.51

Rebuilt from roi_results.csv with the starter's budget_matched_random; the benchmark's own seed is reproduced exactly (checked by the script).
Exact average over all random picks: each region gets the slow scan with chance k / n, k = regions the quality gate upgraded in that specimen (no seed needed).
Made by scripts/plots_random_seeds.py. Do not edit by hand; rerun the script.
