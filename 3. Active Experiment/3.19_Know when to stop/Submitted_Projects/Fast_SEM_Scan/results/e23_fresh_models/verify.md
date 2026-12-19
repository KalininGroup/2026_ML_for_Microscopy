# E23 check: recomputed with plain pandas

`scripts/e23_verify.py` imports nothing from `src/` or the E12/E23 scripts. It traces every input fraction to its source, recomputes the rule from `fractions.csv` alone and compares every count with `trios.csv`, `sweep.csv` and `summary.json`.

## 1. Inputs against their sources

- 12 fields, all six seeds: 72 fast fractions equal the caches' meta.json.
- 12 fields, seeds 0-2: 72 fast and fused fractions equal results/e3/heldout.csv.
- Other microscopes, seeds 0-2: 35 images x 9 values equal E12's stored rows.
- Other microscopes, seeds 3-5: 105 fast and fused fractions equal other_sem_seeds345.csv.

## 2. All 20 trios at 2.5 points

| Set | Trios with 0 wrong accepts | 1 | 2 or more |
|---|---|---|---|
| main | 17 | 3 | 0 |
| other | 4 | 8 | 8 |

| Trio | Set | Wrong accepts | Answered | Mean error, answered (points) | Beam (x fast scan) |
|---|---|---|---|---|---|
| 0-1-2 | main | 0 | 12/12 | 1.97 | 7.25 |
| 0-1-2 | other | 0 | 27/35 | 2.03 | 7.21 |
| 3-4-5 | main | 1 | 9/12 | 2.38 | 7.25 |
| 3-4-5 | other | 2 | 26/35 | 2.18 | 7.12 |

Sweep rows recomputed: 28. Predictions: 1a false, 1b false, 2 true, 3 false. Verdict: Fails.

Result: MATCH. Largest float difference against trios.csv 2.66e-15 (order 1e-16 can only come from the order of summation).

Written 2026-12-17T03:27:16-05:00.
