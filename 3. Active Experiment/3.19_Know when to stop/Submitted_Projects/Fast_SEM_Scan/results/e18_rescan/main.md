# E18 main run: 12 held-out fields

Design fixed in `logs/e18_choices_before_run.md` Part 2: 4x256/paste-32, final slow_only, margin 2.5 pp, tau 2.5 pp. Post hoc: the whole-field fast and slow errors of these fields were known before the design was fixed.

Inference check: starter-only fresh fast fractions against results/e3/heldout.csv, largest difference 0.

## starter

| Policy | Wrong accepts | Accepted | Error, all (pp) | Beam (x fast) | Full slow scans |
|---|---|---|---|---|---|
| E18 | 0 | 10/12 | 1.42 | 20.82 | 6 |
| E12 (same final estimate) | 0 | 11/12 | 1.99 | 7.25 | 3 |
| Always slow | 0 | 12/12 | 1.17 | 26.00 | 12 |
| E12 as published (fused) | 0 | 12/12 | 1.97 | 7.25 | 3 |
| Always slow (fused) | 0 | 12/12 | 1.44 | 26.00 | 12 |
| Always fast | 2 | 12/12 | 3.00 | 1.00 | 0 |
| Same full slow scans per specimen, random fields (16) | 0.50 | 12/12 | 1.69 | 13.50 | 6 |

Bad fast fields 2; caught by the range 2; by the rescan 0 of 0; false alarms 3; near misses (accepted, 3-5 pp) 1.

| Field | Fast range | Fast error | D | SE | Corrected error | Decision | Final error |
|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | 4.32 | +6.26 |  |  |  | abstain | -1.21 |
| AsCast_Detail_Vilella | 1.81 | -4.04 | 2.58 | 2.70 | -1.47 | after_rescan_abstain | +1.20 |
| AsCast_Overview_Nital | 6.83 | +1.97 |  |  |  | accept_slow | -1.77 |
| AsCast_Overview_Vilella | 0.33 | +2.66 | -1.21 | 0.44 | 1.45 | accept_fast_after_rescan | +2.66 |
| Q980_0h_WC_Detail_Nital | 0.79 | +1.03 | 0.11 | 0.34 | 1.14 | accept_fast_after_rescan | +1.03 |
| Q980_0h_WC_Detail_Vilella | 0.26 | +0.30 | -0.45 | 0.22 | -0.14 | accept_fast_after_rescan | +0.30 |
| Q980_0h_WC_Overview_Nital | 0.65 | +1.95 | -1.31 | 0.83 | 0.65 | accept_fast_after_rescan | +1.95 |
| Q980_0h_WC_Overview_Vilella | 0.26 | +1.52 | -0.84 | 0.45 | 0.67 | accept_fast_after_rescan | +1.52 |
| Q980_9h_AC_Detail_Nital | 6.43 | -7.11 |  |  |  | accept_slow | +0.29 |
| Q980_9h_AC_Detail_Vilella | 0.03 | +0.42 | 0.09 | 0.09 | 0.51 | accept_fast_after_rescan | +0.42 |
| Q980_9h_AC_Overview_Nital | 0.26 | -4.69 | 3.12 | 2.28 | -1.57 | after_rescan_accept_slow | -3.22 |
| Q980_9h_AC_Overview_Vilella | 0.75 | -4.00 | 3.03 | 2.23 | -0.98 | after_rescan_accept_slow | -1.43 |

## e16

| Policy | Wrong accepts | Accepted | Error, all (pp) | Beam (x fast) | Full slow scans |
|---|---|---|---|---|---|
| E18 | 0 | 10/12 | 1.43 | 18.74 | 5 |
| E12 (same final estimate) | 0 | 11/12 | 1.90 | 7.25 | 3 |
| Always slow | 0 | 12/12 | 1.23 | 26.00 | 12 |
| E12 as published (fused) | 0 | 11/12 | 1.71 | 7.25 | 3 |
| Always slow (fused) | 0 | 12/12 | 1.11 | 26.00 | 12 |
| Always fast | 1 | 12/12 | 2.24 | 1.00 | 0 |
| Same full slow scans per specimen, random fields (24) | 0.50 | 12/12 | 1.80 | 11.42 | 5 |

Bad fast fields 1; caught by the range 1; by the rescan 0 of 0; false alarms 2; near misses (accepted, 3-5 pp) 1.

| Field | Fast range | Fast error | D | SE | Corrected error | Decision | Final error |
|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | 11.31 | +0.49 |  |  |  | abstain | -2.45 |
| AsCast_Detail_Vilella | 1.53 | -4.47 | 4.19 | 4.10 | -0.28 | after_rescan_abstain | +2.59 |
| AsCast_Overview_Nital | 9.49 | +2.55 |  |  |  | accept_slow | -3.59 |
| AsCast_Overview_Vilella | 0.22 | +0.53 | -0.20 | 0.15 | 0.32 | accept_fast_after_rescan | +0.53 |
| Q980_0h_WC_Detail_Nital | 0.61 | +0.97 | -0.06 | 0.23 | 0.91 | accept_fast_after_rescan | +0.97 |
| Q980_0h_WC_Detail_Vilella | 0.32 | +0.21 | -0.46 | 0.18 | -0.25 | accept_fast_after_rescan | +0.21 |
| Q980_0h_WC_Overview_Nital | 0.14 | +2.48 | -1.26 | 0.97 | 1.22 | accept_fast_after_rescan | +2.48 |
| Q980_0h_WC_Overview_Vilella | 0.28 | +1.87 | -0.82 | 0.30 | 1.05 | accept_fast_after_rescan | +1.87 |
| Q980_9h_AC_Detail_Nital | 6.33 | -7.20 |  |  |  | accept_slow | +0.15 |
| Q980_9h_AC_Detail_Vilella | 0.05 | +0.44 | 0.06 | 0.06 | 0.50 | accept_fast_after_rescan | +0.44 |
| Q980_9h_AC_Overview_Nital | 0.57 | -4.18 | 5.90 | 4.28 | 1.72 | after_rescan_accept_slow | -0.38 |
| Q980_9h_AC_Overview_Vilella | 0.44 | -1.47 | 0.60 | 0.57 | -0.86 | accept_fast_after_rescan | -1.47 |

## e17

| Policy | Wrong accepts | Accepted | Error, all (pp) | Beam (x fast) | Full slow scans |
|---|---|---|---|---|---|
| E18 | 0 | 12/12 | 1.74 | 15.39 | 3 |
| E12 (same final estimate) | 0 | 12/12 | 2.01 | 5.17 | 2 |
| Always slow | 0 | 12/12 | 1.31 | 26.00 | 12 |
| E12 as published (fused) | 0 | 11/12 | 1.73 | 5.17 | 2 |
| Always slow (fused) | 0 | 12/12 | 1.32 | 26.00 | 12 |
| Always fast | 0 | 12/12 | 2.09 | 1.00 | 0 |
| Same full slow scans per specimen, random fields (24) | 0.00 | 12/12 | 1.90 | 7.25 | 3 |

Bad fast fields 0; caught by the range 0; by the rescan 0 of 0; false alarms 1; near misses (accepted, 3-5 pp) 3.

| Field | Fast range | Fast error | D | SE | Corrected error | Decision | Final error |
|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | 6.42 | +4.21 |  |  |  | accept_slow | -3.08 |
| AsCast_Detail_Vilella | 0.52 | -4.70 | 0.34 | 0.25 | -4.35 | accept_fast_after_rescan | -4.70 |
| AsCast_Overview_Nital | 2.69 | +3.33 |  |  |  | accept_slow | -3.55 |
| AsCast_Overview_Vilella | 0.15 | +0.93 | -0.73 | 0.28 | 0.19 | accept_fast_after_rescan | +0.93 |
| Q980_0h_WC_Detail_Nital | 0.42 | +1.26 | 0.02 | 0.15 | 1.29 | accept_fast_after_rescan | +1.26 |
| Q980_0h_WC_Detail_Vilella | 0.08 | +0.33 | -0.44 | 0.15 | -0.11 | accept_fast_after_rescan | +0.33 |
| Q980_0h_WC_Overview_Nital | 1.33 | +2.69 | -1.93 | 1.19 | 0.76 | accept_fast_after_rescan | +2.69 |
| Q980_0h_WC_Overview_Vilella | 0.81 | +1.44 | -1.00 | 0.48 | 0.43 | accept_fast_after_rescan | +1.44 |
| Q980_9h_AC_Detail_Nital | 0.56 | +0.46 | 0.04 | 0.84 | 0.50 | accept_fast_after_rescan | +0.46 |
| Q980_9h_AC_Detail_Vilella | 0.06 | +0.51 | 0.20 | 0.16 | 0.70 | accept_fast_after_rescan | +0.51 |
| Q980_9h_AC_Overview_Nital | 0.93 | -3.79 | 5.68 | 4.05 | 1.89 | after_rescan_accept_slow | -0.50 |
| Q980_9h_AC_Overview_Vilella | 0.20 | -1.40 | 0.49 | 0.46 | -0.91 | accept_fast_after_rescan | -1.40 |

