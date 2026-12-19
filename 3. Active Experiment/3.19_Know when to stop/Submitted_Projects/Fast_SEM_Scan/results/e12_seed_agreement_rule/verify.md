# E12 check: 12 held-out fields recomputed with plain pandas

`scripts/e12_verify.py` reads only `main_fields_rows.csv` (per-seed fractions, reference fraction, view costs) and recomputes ranges, decisions, estimates, errors, beam and every sweep number; it compares them with the E12 script's per-field columns and `sweep.csv`.

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam | Slow scans |
|---|---|---|---|---|---|---|
| 1.0 | 0 | 0.75 | 1.75 | 2.06 | 9.33 | 4 |
| 1.5 | 0 | 0.75 | 1.75 | 2.06 | 9.33 | 4 |
| 2.0 | 0 | 0.92 | 1.97 | 2.05 | 7.25 | 3 |
| 2.5 | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 |
| 3.0 | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 |
| 3.5 | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 |
| 4.0 | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 |

Result: MATCH. Decisions and integers identical: yes; largest absolute difference of any float 8.88e-16; every float within 1e-12 and identical at 2 decimals: yes. (A difference of order 1e-16 can only come from the order of summation.)

Written 2026-12-15T12:06:33-05:00.
