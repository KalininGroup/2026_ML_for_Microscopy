# Error against raw beam cost (E4, both arms): the numbers in fig_error_cost_raw.png

Beam cost = sum of `cost_charged` over the 12 held-out regions / sum of their `cost_bse_low` (always_low = 1). Error = forced-answer error over all 12 regions (pp): `error_pp` at each region's final estimate, abstained regions included, mean within specimen then over specimens; recomputed from `policy_results.csv` and equal to `summary.json` `mae_all_pp` (table3.md) for every row. Coverage = `summary.json` coverage; wrong accepts = accepted regions with error above 5 pp. table3.md's "low-view units" average the per-region cost ratio, so its cost column differs from this one. ours@B0 acquires bse_low only and is always_low by construction (same point).

## Preregistered arm: bse_low -> se_low -> bse_high

| Policy | Seed | Beam cost (x fast scan) | Error, all 12 regions (pp) | Coverage | Accepted | Wrong accepts |
|---|---|---|---|---|---|---|
| always_low | 0 | 1.00 | 2.43 | 1.00 | 12/12 | 0 |
| always_low | 1 | 1.00 | 3.24 | 1.00 | 12/12 | 2 |
| always_low | 2 | 1.00 | 3.60 | 1.00 | 12/12 | 3 |
| always_bse_se_low | 0 | 2.00 | 1.48 | 1.00 | 12/12 | 0 |
| always_bse_se_low | 1 | 2.00 | 3.20 | 1.00 | 12/12 | 2 |
| always_bse_se_low | 2 | 2.00 | 4.33 | 1.00 | 12/12 | 3 |
| always_high | 0 | 26.00 | 1.47 | 1.00 | 12/12 | 0 |
| always_high | 1 | 26.00 | 1.58 | 1.00 | 12/12 | 0 |
| always_high | 2 | 26.00 | 1.53 | 1.00 | 12/12 | 0 |
| ours@B0 | 0 | 1.00 | 2.43 | 0.75 | 9/12 | 0 |
| ours@B0 | 1 | 1.00 | 3.24 | 0.75 | 9/12 | 0 |
| ours@B0 | 2 | 1.00 | 3.60 | 0.67 | 8/12 | 0 |
| ours@B25 | 0 | 3.27 | 2.20 | 1.00 | 12/12 | 0 |
| ours@B25 | 1 | 3.27 | 3.85 | 1.00 | 12/12 | 2 |
| ours@B25 | 2 | 3.38 | 4.42 | 1.00 | 12/12 | 3 |
| ours@B50 | 0 | 3.27 | 2.20 | 1.00 | 12/12 | 0 |
| ours@B50 | 1 | 3.27 | 3.85 | 1.00 | 12/12 | 2 |
| ours@B50 | 2 | 3.38 | 4.42 | 1.00 | 12/12 | 3 |
| ours@B100 | 0 | 3.27 | 2.20 | 1.00 | 12/12 | 0 |
| ours@B100 | 1 | 3.27 | 3.85 | 1.00 | 12/12 | 2 |
| ours@B100 | 2 | 3.38 | 4.42 | 1.00 | 12/12 | 3 |

Equal-beam random arm at B100, seed 0, at beam cost 3.27: exact mean 2.28 pp (min 2.20, max 2.37); per-fold exact statistics averaged over the three folds (summary.json `equal_cost_random` -> 0 -> B100 -> charged -> per_fold). Forced answer, coverage 1.

## BSE-only arm (deviation D1, post hoc): bse_low -> bse_high

| Policy | Seed | Beam cost (x fast scan) | Error, all 12 regions (pp) | Coverage | Accepted | Wrong accepts |
|---|---|---|---|---|---|---|
| always_low | 0 | 1.00 | 2.43 | 1.00 | 12/12 | 0 |
| always_low | 1 | 1.00 | 3.24 | 1.00 | 12/12 | 2 |
| always_low | 2 | 1.00 | 3.60 | 1.00 | 12/12 | 3 |
| always_bse_se_low | 0 | 2.00 | 1.48 | 1.00 | 12/12 | 0 |
| always_bse_se_low | 1 | 2.00 | 3.20 | 1.00 | 12/12 | 2 |
| always_bse_se_low | 2 | 2.00 | 4.33 | 1.00 | 12/12 | 3 |
| always_high | 0 | 26.00 | 1.47 | 1.00 | 12/12 | 0 |
| always_high | 1 | 26.00 | 1.58 | 1.00 | 12/12 | 0 |
| always_high | 2 | 26.00 | 1.53 | 1.00 | 12/12 | 0 |
| ours@B0 | 0 | 1.00 | 2.43 | 0.75 | 9/12 | 0 |
| ours@B0 | 1 | 1.00 | 3.24 | 0.75 | 9/12 | 0 |
| ours@B0 | 2 | 1.00 | 3.60 | 0.67 | 8/12 | 0 |
| ours@B25 | 0 | 5.17 | 1.88 | 0.92 | 11/12 | 0 |
| ours@B25 | 1 | 5.17 | 2.17 | 0.83 | 10/12 | 0 |
| ours@B25 | 2 | 5.17 | 2.34 | 0.75 | 9/12 | 0 |
| ours@B50 | 0 | 7.25 | 1.86 | 1.00 | 12/12 | 0 |
| ours@B50 | 1 | 7.25 | 2.13 | 0.92 | 11/12 | 0 |
| ours@B50 | 2 | 7.25 | 2.23 | 0.83 | 10/12 | 0 |
| ours@B100 | 0 | 7.25 | 1.86 | 1.00 | 12/12 | 0 |
| ours@B100 | 1 | 7.25 | 2.13 | 0.92 | 11/12 | 0 |
| ours@B100 | 2 | 9.33 | 1.83 | 0.92 | 11/12 | 0 |

Equal-beam random arm at B100, seed 0, at beam cost 7.25: exact mean 2.07 pp (min 1.79, max 2.32); per-fold exact statistics averaged over the three folds (summary.json `equal_cost_random` -> 0 -> B100 -> charged -> per_fold). Forced answer, coverage 1.

---
Inputs: results/e4/policy_results.csv sha256 14bbc6df9e51adbc17043ba69b71abd367436d2dbd66f79f46bae79430c920dd; results/e4/summary.json sha256 8137e34c563441e207ab3bba423f2ffcd0213dcbb95eb1605432a6ce688f6d14; results/e4_bse_low_bse_high/policy_results.csv sha256 f2ac0d932aa6f4b5b560a60fc087c93a255368c749ba647589db09ead92cdb5d; results/e4_bse_low_bse_high/summary.json sha256 08f07ea145270fdc8f8722fdad8f59ecf1e6776e0b2d81c81495e085760e7db1.
Written 2026-12-15T01:48:20-05:00 (2026-12-15T06:48:20+00:00) by scripts/fig_error_cost_raw.py.
