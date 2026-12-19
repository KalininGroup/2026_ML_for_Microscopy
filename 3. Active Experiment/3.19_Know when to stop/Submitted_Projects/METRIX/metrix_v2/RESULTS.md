# METRIX-v2 exploratory variants: results (negative)

Status: **RETROSPECTIVE / EXPLORATORY.** Outer labels were exposed before this work, so this is not
a confirmatory test (see `PREREGISTRATION.md`, written 09:15 ICT before any code was run).
Command: `C:\Python314\python.exe metrix_v2/run_v2.py` (about 4 min). Outputs are in `metrix_v2/results/`.

## Sanity check
With w = 0.5, the v2 pair estimate reproduces frozen `METRIX_pair` (`results/v1_outer/rows.csv`) for all
12 ROIs: **max |diff| = 0.000e+00**. Pytest `metrix_v2/test_v2.py`: `4 passed, 1 warning`.

## Training-only selected parameters (per outer fold)
| held-out | w (BSE-low weight) | T_b (V2b) | k_c (V2c) | SE offset |
|---|---|---|---|---|
| AsCast | 0.35 | 0.50 | 0.02 | -0.260 |
| Q980_0h_WC | 0.75 | 0.60 | 0.02 | -0.230 |
| Q980_9h_AC | 0.00 | 0.60 | 0.10 | -0.178 |

The fusion weight is unstable across folds: it is chosen from 8 inner records drawn from 2 specimens.

## Outer results (12 ROIs, 3 specimens; MAE in pp is the macro average over specimens)
| policy | coverage | all-region MAE | accepted MAE | IoU (acc.) | wrong stops @5pp | acquisitions | total cost |
|---|---|---|---|---|---|---|---|
| training mean (frozen) | 1.00 | 14.26 | 14.26 | n/a | 12 | 12 | 5.03M |
| always BSE-low (frozen) | 1.00 | 15.67 | 15.67 | 0.480 | 9 | 12 | 5.03M |
| always BSE-high (frozen) | 1.00 | 14.41 | 14.41 | 0.566 | 8 | 24 | 130.9M |
| calibrated SE (frozen) | 1.00 | **10.19** | 10.19 | 0.361 | 8 | 24 | 10.07M |
| low-dwell pair, w=0.5 (frozen) | 1.00 | 11.30 | 11.30 | 0.480 | 8 | 24 | 10.07M |
| v1 adaptive (frozen) | 0.92 | 11.32 | 8.20 | 0.521 | 7 | 25 | 20.55M |
| immediate abstention T=0.70 (frozen) | 0.92 | 11.30 | 8.20 | n/a | 7 | 24 | 10.07M |
| random equal-cost, mean of 20 seeds (frozen) | 1.00 | 11.27 | n/a | n/a | 8 (0.667 x 12) | n/a | 20.55M |
| U1 tau=5 (frozen) | 0.00 | 11.30 | n/a | n/a | 0 | 24 | 10.07M |
| **V2a** w cross-fit + D<=0.70 | 0.92 | 13.06 | 10.27 | 0.521 | 9 | 24 | 10.07M |
| **V2b** w cross-fit + inner-selected D gate | 0.25 | 13.06 | 15.13 | 0.496 | 3 | 24 | 10.07M |
| **V2c** w cross-fit + inner-selected abs(L-S) gate | 0.33 | 13.06 | 13.50 | 0.458 | 4 | 24 | 10.07M |
| diagnostic: w cross-fit, always accept | 1.00 | 13.06 | 13.06 | 0.480 | 10 | 24 | 10.07M |
| random gate matched to V2a, 20 seeds | 0.92 | 13.06 | 12.46 +/- 1.86 | n/a | 9.35 +/- 0.49 | 24 | 10.07M |
| random gate matched to V2b, 20 seeds | 0.25 | 13.06 | 15.23 +/- 3.50 | n/a | 3.0 | 24 | 10.07M |
| random gate matched to V2c, 20 seeds | 0.33 | 13.06 | 13.50 | n/a | 4.0 | 24 | 10.07M |

Per-specimen results are in `results/v2_per_specimen.csv`. For V2a, AsCast had 3/4 ROIs accepted, an accepted MAE of 3.72 pp and 1 wrong stop. Q980_0h_WC had 4/4 accepted, 13.60 pp and 4 wrong stops. Q980_9h_AC had 4/4 accepted, 13.50 pp and 4 wrong stops.

## Verdict (against the pre-registered criterion)
* **No v2 variant beats equal-cost random on all-region MAE.** All variants score 13.06 pp, compared with 11.27 pp for equal-cost random and 11.30 pp for the frozen w=0.5 pair. Selecting the fusion weight by training cross-fit made the estimate **worse by about 1.8 pp**. This is the expected failure mode when a weight is fitted on 2 specimens and the specimen-level bias does not transfer.
* **No variant beats random at matched coverage on wrong stops.** V2a has 9 wrong stops against 9.35 for random. V2b has 3 against 3.0, and V2c has 4 against 4.0. V2c accepts exactly one whole specimen (Q980_9h_AC), so its result is the same as the matched random gate. V2a's accepted MAE (10.27) is lower than the random-gate mean (12.46 +/- 1.86). The difference is about 1.2 SD over n = 3 specimens, so it is not evidence of a working gate. V2a also accepts exactly the same ROIs as frozen immediate abstention, with the same accepted IoU of 0.521. However, its accepted MAE is worse than frozen (10.27 vs 8.20) because of the changed w.
* The lower wrong-stop counts of V2b and V2c come only from lower coverage, and the matched random gate reproduces them exactly. They are not superior.
* Conclusion: the v2 family is a **negative result**. Nothing in v2 justifies replacing frozen v1, the w=0.5 pair, or immediate abstention. The best fixed-cost single estimate in this table is still the frozen calibrated SE (10.19 pp). It was not chosen by a stopping rule.

## Limitations
* Only n = 3 specimens (12 ROIs), so the effective n for generalisation is about 3. Inner selection uses 8 records from 2 specimens.
* Outer labels were exposed before this work. Removing the BSE-high purchase was motivated by outer knowledge: BSE-high changed 0/12 outcomes retrospectively.
* The starter masks are approximate annotations, and IoU uses the BSE-low Otsu mask for every variant.
* The cost proxy is dwell x pixels and does not measure time or dose.
* The matched random gate controls for coverage only. Its seeds fix the number of accepted ROIs per fold, not which specimen they come from.
