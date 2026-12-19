# E9: stop rule with an extrapolation guard (post hoc, found after D2)

Guard: accept only if the predicted error is at most 5 pp and no feature of the chosen risk model lies outside the range seen on the fold's 8 calibration fields; a blocked field is treated like a rejected one. Nothing is refitted. The guard was designed after the D2 wrong accepts had been seen to be extrapolations, so the wrong accepts it removes in the BSE-only order are not evidence; its cost in coverage and beam is the new information. Choices fixed before the computation: `logs/e9_choices_before_run.md`.

Check: without the guard the replay equals all 600 `ours@` rows of the E4 `policy_results.csv` files (final state, accepted, cost, error).

Error = forced-answer error over all 12 fields (pp), mean within specimen then over specimens. Beam = sum of the cost of the views taken / sum of the cost of the 12 fast BSE images.

## Order: bse_low -> se_low -> bse_high -> abstain

| Run | Seed | Budget | Rule | Wrong accepts | Coverage | Error (pp) | Accepted only (pp) | Slow scans | Beam (x fast scan) |
|---|---|---|---|---|---|---|---|---|---|
| primary (risk models of inner seed 0) | 0 | B0 | no guard | 0 | 0.75 | 2.43 | 2.53 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 0 | B0 | guard | 0 | 0.67 | 2.43 | 2.93 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 0 | B100 | no guard | 0 | 1.00 | 2.20 | 2.20 | 1 | 3.27 |
| primary (risk models of inner seed 0) | 0 | B100 | guard | 0 | 0.75 | 2.16 | 2.91 | 3 | 7.54 |
| primary (risk models of inner seed 0) | 1 | B0 | no guard | 0 | 0.75 | 3.24 | 2.67 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 1 | B0 | guard | 0 | 0.67 | 3.24 | 3.12 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 1 | B100 | no guard | 2 | 1.00 | 3.85 | 3.85 | 1 | 3.27 |
| primary (risk models of inner seed 0) | 1 | B100 | guard | 2 | 0.83 | 3.84 | 4.54 | 2 | 5.46 |
| primary (risk models of inner seed 0) | 2 | B0 | no guard | 0 | 0.67 | 3.60 | 2.39 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 2 | B0 | guard | 0 | 0.58 | 3.60 | 2.84 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 2 | B100 | no guard | 3 | 1.00 | 4.42 | 4.42 | 1 | 3.38 |
| primary (risk models of inner seed 0) | 2 | B100 | guard | 3 | 0.92 | 4.41 | 4.84 | 2 | 5.56 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B0 | no guard | 1 | 0.92 | 3.24 | 2.77 | 0 | 1.00 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B0 | guard | 0 | 0.58 | 3.24 | 3.22 | 0 | 1.00 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B100 | no guard | 1 | 1.00 | 2.66 | 2.66 | 0 | 1.06 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B100 | guard | 2 | 0.83 | 3.95 | 4.34 | 2 | 5.56 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B0 | no guard | 2 | 0.92 | 3.60 | 3.07 | 0 | 1.00 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B0 | guard | 0 | 0.67 | 3.60 | 2.84 | 0 | 1.00 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B100 | no guard | 3 | 1.00 | 3.44 | 3.44 | 1 | 3.15 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B100 | guard | 3 | 0.92 | 3.92 | 4.35 | 3 | 7.54 |

Wrong accepts that remain with the guard (B100):
- primary (risk models of inner seed 0), seed 1: AsCast_Detail_Nital at bse_low+se_low, +6.16 pp, predicted 1.10 pp
- primary (risk models of inner seed 0), seed 1: AsCast_Overview_Nital at bse_low+se_low, +17.96 pp, predicted 1.43 pp
- primary (risk models of inner seed 0), seed 2: AsCast_Detail_Nital at bse_low+se_low, +7.05 pp, predicted 1.21 pp
- primary (risk models of inner seed 0), seed 2: AsCast_Overview_Nital at bse_low+se_low, +19.61 pp, predicted 1.37 pp
- primary (risk models of inner seed 0), seed 2: Q980_9h_AC_Detail_Nital at bse_low+se_low+bse_high, -7.50 pp, predicted 4.15 pp
- D2, seed 1 (risk models of inner seed 1), seed 1: AsCast_Detail_Nital at bse_low+se_low, +6.16 pp, predicted 2.87 pp
- D2, seed 1 (risk models of inner seed 1), seed 1: AsCast_Overview_Nital at bse_low+se_low, +17.96 pp, predicted 2.66 pp
- D2, seed 2 (risk models of inner seed 2), seed 2: AsCast_Detail_Nital at bse_low+se_low, +7.05 pp, predicted 1.49 pp
- D2, seed 2 (risk models of inner seed 2), seed 2: AsCast_Overview_Nital at bse_low+se_low+bse_high, +12.65 pp, predicted 1.91 pp
- D2, seed 2 (risk models of inner seed 2), seed 2: Q980_9h_AC_Detail_Nital at bse_low+se_low+bse_high, -7.50 pp, predicted 2.46 pp

Fields within 5 pp that the guard abstained on at B100 (accepted without the guard):
- primary (risk models of inner seed 0), seed 0: AsCast_Overview_Nital at bse_low+se_low+bse_high, -2.38 pp, blocked by sdc
- primary (risk models of inner seed 0), seed 0: Q980_9h_AC_Detail_Nital at bse_low+se_low+bse_high, -0.10 pp, blocked by uncertain_share+disagree_frac
- primary (risk models of inner seed 0), seed 0: Q980_9h_AC_Detail_Vilella at bse_low+se_low+bse_high, +0.25 pp, blocked by uncertain_share+disagree_frac
- primary (risk models of inner seed 0), seed 1: Q980_9h_AC_Detail_Nital at bse_low+se_low+bse_high, -0.34 pp, blocked by uncertain_share+disagree_frac
- primary (risk models of inner seed 0), seed 1: Q980_9h_AC_Detail_Vilella at bse_low+se_low+bse_high, +0.25 pp, blocked by uncertain_share+disagree_frac
- primary (risk models of inner seed 0), seed 2: Q980_9h_AC_Detail_Vilella at bse_low+se_low+bse_high, +0.27 pp, blocked by uncertain_share+disagree_frac
- D2, seed 1 (risk models of inner seed 1), seed 1: Q980_0h_WC_Detail_Vilella at bse_low+se_low+bse_high, +0.25 pp, blocked by disagree_frac
- D2, seed 1 (risk models of inner seed 1), seed 1: Q980_9h_AC_Detail_Vilella at bse_low+se_low+bse_high, +0.25 pp, blocked by thr_sens+tta_spread
- D2, seed 2 (risk models of inner seed 2), seed 2: Q980_9h_AC_Detail_Vilella at bse_low+se_low+bse_high, +0.27 pp, blocked by thr_sens+disagree_pixels

## Order: bse_low -> bse_high -> abstain

| Run | Seed | Budget | Rule | Wrong accepts | Coverage | Error (pp) | Accepted only (pp) | Slow scans | Beam (x fast scan) |
|---|---|---|---|---|---|---|---|---|---|
| primary (risk models of inner seed 0) | 0 | B0 | no guard | 0 | 0.75 | 2.43 | 2.53 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 0 | B0 | guard | 0 | 0.67 | 2.43 | 2.93 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 0 | B100 | no guard | 0 | 1.00 | 1.86 | 1.86 | 3 | 7.25 |
| primary (risk models of inner seed 0) | 0 | B100 | guard | 0 | 0.92 | 1.85 | 2.06 | 4 | 9.33 |
| primary (risk models of inner seed 0) | 1 | B0 | no guard | 0 | 0.75 | 3.24 | 2.67 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 1 | B0 | guard | 0 | 0.67 | 3.24 | 3.12 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 1 | B100 | no guard | 0 | 0.92 | 2.13 | 2.39 | 3 | 7.25 |
| primary (risk models of inner seed 0) | 1 | B100 | guard | 0 | 0.75 | 2.12 | 2.93 | 4 | 9.33 |
| primary (risk models of inner seed 0) | 2 | B0 | no guard | 0 | 0.67 | 3.60 | 2.39 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 2 | B0 | guard | 0 | 0.58 | 3.60 | 2.84 | 0 | 1.00 |
| primary (risk models of inner seed 0) | 2 | B100 | no guard | 0 | 0.92 | 1.83 | 2.08 | 4 | 9.33 |
| primary (risk models of inner seed 0) | 2 | B100 | guard | 0 | 0.75 | 1.82 | 2.70 | 5 | 11.42 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B0 | no guard | 1 | 0.92 | 3.24 | 2.77 | 0 | 1.00 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B0 | guard | 0 | 0.58 | 3.24 | 3.22 | 0 | 1.00 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B100 | no guard | 1 | 1.00 | 2.51 | 2.51 | 1 | 3.08 |
| D2, seed 1 (risk models of inner seed 1) | 1 | B100 | guard | 0 | 0.75 | 2.10 | 2.53 | 5 | 11.42 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B0 | no guard | 2 | 0.92 | 3.60 | 3.07 | 0 | 1.00 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B0 | guard | 0 | 0.67 | 3.60 | 2.84 | 0 | 1.00 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B100 | no guard | 2 | 1.00 | 2.82 | 2.82 | 1 | 3.08 |
| D2, seed 2 (risk models of inner seed 2) | 2 | B100 | guard | 0 | 0.75 | 1.92 | 2.36 | 4 | 9.33 |

Wrong accepts that remain with the guard (B100):
- none

Fields within 5 pp that the guard abstained on at B100 (accepted without the guard):
- primary (risk models of inner seed 0), seed 0: Q980_9h_AC_Detail_Vilella at bse_low+bse_high, +0.31 pp, blocked by tta_spread
- primary (risk models of inner seed 0), seed 1: AsCast_Overview_Nital at bse_low+bse_high, -1.94 pp, blocked by sdc
- primary (risk models of inner seed 0), seed 1: Q980_9h_AC_Detail_Vilella at bse_low+bse_high, +0.32 pp, blocked by tta_spread
- primary (risk models of inner seed 0), seed 2: AsCast_Overview_Nital at bse_low+bse_high, -0.30 pp, blocked by sdc
- primary (risk models of inner seed 0), seed 2: Q980_9h_AC_Detail_Vilella at bse_low+bse_high, +0.34 pp, blocked by tta_spread
- D2, seed 1 (risk models of inner seed 1), seed 1: AsCast_Overview_Nital at bse_low+bse_high, -1.94 pp, blocked by sdc
- D2, seed 1 (risk models of inner seed 1), seed 1: Q980_0h_WC_Detail_Vilella at bse_low+bse_high, +0.21 pp, blocked by sdc
- D2, seed 1 (risk models of inner seed 1), seed 1: Q980_9h_AC_Detail_Vilella at bse_low+bse_high, +0.32 pp, blocked by tta_spread
- D2, seed 2 (risk models of inner seed 2), seed 2: AsCast_Detail_Nital at bse_low+bse_high, +2.79 pp, blocked by tta_spread
- D2, seed 2 (risk models of inner seed 2), seed 2: AsCast_Overview_Nital at bse_low+bse_high, -0.30 pp, blocked by sdc+tta_spread
- D2, seed 2 (risk models of inner seed 2), seed 2: Q980_9h_AC_Detail_Vilella at bse_low+bse_high, +0.34 pp, blocked by tta_spread

---
Inputs (sha256): results\e3\heldout.csv 7225016b31b45058dc6cce0cf07585fb45129c3fafba970ffe8036fbb815741a; results\e4\policy_results.csv 14bbc6df9e51adbc17043ba69b71abd367436d2dbd66f79f46bae79430c920dd; results\e4_bse_low_bse_high\policy_results.csv f2ac0d932aa6f4b5b560a60fc087c93a255368c749ba647589db09ead92cdb5d; results\e3_seed1\heldout.csv b8e6b5c437e090ded8b1bf40c83acaa730e8a3d3f90eae5b85bd7f2d78e924d9; results\e4_seed1\policy_results.csv 766c79e21e140a5bdaeb111118f94a06ce287ba1af6635f14ccc9445b1b08628; results\e4_seed1_bse_low_bse_high\policy_results.csv ef5fcbf4e67049ee92db1b472ff77ac31faf0a9f631095f37fd33eeb44762f02; results\e3_seed2\heldout.csv 67137d69cef8dd104390285a6635ef553cf7571ad8cb72032ad43390bab95708; results\e4_seed2\policy_results.csv 564df2d50df6abccee64eb02734c97cb35b5fa35e692b3d932cc5ee1f4168ec4; results\e4_seed2_bse_low_bse_high\policy_results.csv f327d3aa79c671e7e185159564cc0e01f1007534aa0d38194470b655bafc02db.
Written 2026-12-15T02:39:28-05:00 by scripts/e9_extrapolation_guard.py.
