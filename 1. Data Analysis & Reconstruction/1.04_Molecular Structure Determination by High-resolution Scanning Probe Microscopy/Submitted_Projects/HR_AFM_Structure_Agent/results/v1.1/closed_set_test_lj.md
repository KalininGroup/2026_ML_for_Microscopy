# Closed-set physics-only on the 30 exact TEST cases: v1.0 (electrostatics) vs v1.1 (LJ-only)

**Label: post-hoc (v1.1).** LJ-only was chosen on dev (closed_set_dev.md) after the v1.0 test results were known; this is one evaluation of that choice on test, nothing tuned on test. No API calls.

Same cases (night_A2_cases.csv, exact), candidates (the 3 test molecules) and method (match_score NCC, best of 3 tip heights) as the v1.0 physics-only baseline in results/final. CIs: Clopper-Pearson 95 %.

| molecule | n | v1.0 published | v1.0 recomputed | v1.1 LJ-only | changed cases (v1.0 -> LJ) |
|---|---|---|---|---|---|
| H2Pc | 15 | 11/15 (45%–92%) | 11/15 (45%–92%) | 12/15 (52%–96%) | H2Pc-120 ✗→✓ |
| TOAT | 7 | 7/7 (59%–100%) | 7/7 (59%–100%) | 7/7 (59%–100%) | – |
| TOAT-Cl-2Br | 8 | 5/8 (24%–92%) | 5/8 (24%–92%) | 6/8 (35%–97%) | TOAT-Cl-2Br-419 ✗→✓ |
| all | 30 | 23/30 (58%–90%) | 23/30 (58%–90%) | 25/30 (65%–94%) | TOAT-Cl-2Br-419 ✗→✓, H2Pc-120 ✗→✓ |

Closed-set chance (expected) = 35 %. The closed-set prior is not available for unknown samples.
