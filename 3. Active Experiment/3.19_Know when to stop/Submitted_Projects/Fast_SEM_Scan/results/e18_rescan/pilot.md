# E18 pilot: partial slow rescan on the inner rows (training specimens only)

Run 2026-12-16T04:37-05:00. Rules: `logs/e18_choices_before_run.md` Part 1 (written before any window number). 24 inner rows of E12's inner check: each field read by the three inner models (seeds 0-2) trained on one other specimen; cached full maps (`cache/probs/inner_*`) and real window readings by the same models (`runs/inner_*`). No outer map and no E15/E16/E17 model was used.

Margin 2.5 pp, tau 2.5 pp. Bad row: fast estimate (mean of three) more than 5 pp off. Beam: dwell x pixels over the fast scan's. Error: starter `summarize()` weighting (fields within a calibration specimen, then specimens), forced answer.

## 1. Choice of the configuration (no label used)

Fidelity = RMS over 24 rows of (D_real - Delta_full); Delta_full = full slow minus full fast fraction, three-seed means. Sampling = RMS(D_crop - Delta_full), crop = slow window cut from the full slow map. Reader = RMS(D_real - D_crop).

| Configuration | Scanned px | Window beam, Nital / Vilella (x fast) | Fidelity, 24 rows | Fidelity, 15 rows reaching the rescan | Sampling | Reader |
|---|---|---|---|---|---|---|
| 4x160/paste-0 | 102,400 | 3.26 / 1.95 | 5.90 | 1.69 | 3.72 | 6.00 |
| 4x192/paste-0 | 147,456 | 4.69 / 2.81 | 5.51 | 2.38 | 3.23 | 5.24 |
| 9x128/paste-0 | 147,456 | 4.69 / 2.81 | 5.96 | 2.83 | 1.84 | 4.45 |
| 4x160/paste-32 | 200,704 | 6.38 / 3.83 | 4.94 | 2.42 | 3.73 | 4.08 |
| 4x160/pool-32 | 200,704 | 6.38 / 3.83 | 6.82 | 7.24 | 3.73 | 6.36 |
| 4x192/paste-32 | 262,144 | 8.33 / 5.00 | 3.64 | 1.17 | 3.22 | 1.65 |
| 4x192/pool-32 | 262,144 | 8.33 / 5.00 | 6.41 | 6.96 | 3.22 | 5.78 |
| 4x256/paste-0 | 262,144 | 8.33 / 5.00 | 3.33 | 0.96 | 2.45 | 1.77 |
| 9x128/paste-32 | 331,776 | 10.55 / 6.33 | 6.20 | 2.11 | 1.84 | 4.74 |
| 9x128/pool-32 | 331,776 | 10.55 / 6.33 | 6.09 | 4.23 | 1.84 | 5.27 |
| 4x256/paste-32 **chosen** | 409,600 | 13.02 / 7.81 | 2.72 | 0.78 | 2.46 | 1.23 |
| 4x256/pool-32 | 409,600 | 13.02 / 7.81 | 3.13 | 1.07 | 2.46 | 1.30 |

Rule: cheapest with fidelity <= 1.25 pp. Chosen: **4x256/paste-32** (does NOT meet the bar).

## 2. Estimate after a full slow scan

Always-slow error over the 24 rows, three-seed mean: fused 2.41 pp, slow-only 1.59 pp. Rule: slow-only only if lower by more than 0.2 pp. Chosen: **slow_only**.

## 3. Every configuration on the 24 rows (real windows, final estimate as chosen)

| Configuration | Rescans | Flagged | Bad caught by rescan | False alarms | Wrong accepts | Accepted | Error, all (pp) | Beam (x fast) | Full slow scans |
|---|---|---|---|---|---|---|---|---|---|
| 4x160/paste-0 | 15 | 3 | 1 of 2 | 2 | 2 | 22/24 | 1.76 | 15.03 | 12 |
| 4x192/paste-0 | 15 | 2 | 1 of 2 | 1 | 2 | 22/24 | 1.77 | 14.66 | 11 |
| 9x128/paste-0 | 15 | 4 | 0 of 2 | 4 | 3 | 21/24 | 1.91 | 16.74 | 13 |
| 4x160/paste-32 | 15 | 3 | 1 of 2 | 2 | 2 | 22/24 | 1.74 | 16.49 | 12 |
| 4x160/pool-32 | 15 | 4 | 1 of 2 | 3 | 2 | 21/24 | 1.78 | 17.53 | 13 |
| 4x192/paste-32 | 15 | 2 | 1 of 2 | 1 | 2 | 22/24 | 1.77 | 16.36 | 11 |
| 4x192/pool-32 | 15 | 3 | 1 of 2 | 2 | 2 | 22/24 | 1.76 | 17.41 | 12 |
| 4x256/paste-0 | 15 | 1 | 0 of 2 | 1 | 3 | 22/24 | 1.88 | 15.32 | 10 |
| 9x128/paste-32 | 15 | 3 | 0 of 2 | 3 | 3 | 21/24 | 1.88 | 18.44 | 12 |
| 9x128/pool-32 | 15 | 5 | 0 of 2 | 5 | 3 | 21/24 | 1.89 | 20.53 | 14 |
| 4x256/paste-32 **chosen** | 15 | 2 | 1 of 2 | 1 | 2 | 22/24 | 1.77 | 18.56 | 11 |
| 4x256/pool-32 | 15 | 3 | 1 of 2 | 2 | 2 | 22/24 | 1.76 | 19.60 | 12 |

## 4. Chosen design (4x256/paste-32, final slow_only) next to the controls

| Policy | Wrong accepts | Accepted | Error, all (pp) | Error, accepted (pp) | Beam (x fast) | Full slow scans |
|---|---|---|---|---|---|---|
| **E18, real windows** | 2 | 22/24 | 1.77 | 1.91 | 18.56 | 11 |
| E18, crop bound (optimistic) | 2 | 22/24 | 1.82 | 1.98 | 17.52 | 10 |
| E12, same final estimate (slow_only) | 3 | 22/24 | 1.93 | 2.09 | 10.38 | 9 |
| E12 as published (fused) | 2 | 19/24 | 2.67 | 2.08 | 10.38 | 9 |
| Always slow (slow_only) | 1 | 24/24 | 1.59 | 1.59 | 26.00 | 24 |
| Always slow (fused) | 4 | 24/24 | 2.41 | 2.41 | 26.00 | 24 |
| Always fast | 7 | 24/24 | 3.91 | 3.91 | 1.00 | 0 |
| Same full slow scans per specimen, random rows (20000 assignments, sampled) | 4.12 (1 to 7) | 24/24 | 2.78 (1.66 to 3.79) | | 12.46 | 11 |

Bad rows: 7 of 24; caught by the range (step 1): 5; reaching the rescan: 2; caught by the rescan: 1. False alarms: 1. Crop bound: caught 1, false alarms 0.

## 5. Rows (chosen design; pp; error = estimate - label)

| Inner model | Field | Fast range | Fast error | Delta_full | D crop | D real | SE | Corrected error | Decision | Final error | Shift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AsCast | Q980_0h_WC_Detail_Nital | 6.02 | -0.53 | +2.50 | +2.29 | +2.30 | 2.32 | +1.77 | accept_slow | +1.97 | 0,1 |
| AsCast | Q980_0h_WC_Detail_Vilella | 0.20 | +1.04 | -0.30 | -0.56 | -0.57 | 0.24 | +0.47 | accept_fast_after_rescan | +1.04 | 0,1 |
| AsCast | Q980_0h_WC_Overview_Nital | 7.83 | -10.44 (bad) | +11.93 | +13.10 | +13.10 | 6.94 | +2.66 | accept_slow | +1.49 | -14,-4 |
| AsCast | Q980_0h_WC_Overview_Vilella | 2.42 | +1.65 | -0.89 | -0.53 | -0.53 | 1.23 | +1.13 | accept_fast_after_rescan | +1.65 | -2,0 |
| AsCast | Q980_9h_AC_Detail_Nital | 19.60 | -16.91 (bad) | +17.06 | +8.06 | +5.44 | 2.52 | -11.47 | accept_slow | +0.14 | -6,4 |
| AsCast | Q980_9h_AC_Detail_Vilella | 0.15 | +0.97 | -0.22 | +0.30 | +0.33 | 0.26 | +1.30 | accept_fast_after_rescan | +0.97 | 0,1 |
| AsCast | Q980_9h_AC_Overview_Nital | 12.91 | -13.09 (bad) | +9.91 | +13.15 | +13.09 | 7.55 | +0.00 | accept_slow | -3.18 | 9,-6 |
| AsCast | Q980_9h_AC_Overview_Vilella | 1.75 | -3.00 | +1.85 | +1.59 | +1.58 | 0.93 | -1.41 | accept_fast_after_rescan | -3.00 | 0,1 |
| Q980_0h_WC | AsCast_Detail_Nital | 3.60 | -2.44 | -0.06 | -0.77 | -0.60 | 1.53 | -3.04 | accept_slow | -2.50 | 2,3 |
| Q980_0h_WC | AsCast_Detail_Vilella | 4.35 | -3.81 | +3.24 | +1.64 | +0.84 | 0.68 | -2.96 | abstain | -0.56 | 0,1 |
| Q980_0h_WC | AsCast_Overview_Nital | 6.79 | -7.91 (bad) | +2.69 | -1.74 | -1.33 | 5.07 | -9.23 | accept_slow | -5.22 | -2,-5 |
| Q980_0h_WC | AsCast_Overview_Vilella | 0.99 | +1.59 | -2.57 | -2.32 | -2.21 | 0.70 | -0.62 | accept_fast_after_rescan | +1.59 | 0,1 |
| Q980_0h_WC | Q980_9h_AC_Detail_Nital | 2.87 | -1.68 | +1.83 | +2.20 | +2.04 | 0.92 | +0.37 | accept_slow | +0.16 | -6,4 |
| Q980_0h_WC | Q980_9h_AC_Detail_Vilella | 0.06 | +0.05 | -0.06 | +0.03 | +0.02 | 0.02 | +0.08 | accept_fast_after_rescan | +0.05 | 0,1 |
| Q980_0h_WC | Q980_9h_AC_Overview_Nital | 0.73 | -5.26 (bad) | +0.80 | +2.19 | +2.17 | 1.42 | -3.09 | accept_fast_after_rescan | -5.26 | 9,-6 |
| Q980_0h_WC | Q980_9h_AC_Overview_Vilella | 0.46 | -5.36 (bad) | +2.67 | +2.95 | +2.80 | 2.24 | -2.55 | after_rescan_accept_slow | -2.69 | 0,1 |
| Q980_9h_AC | AsCast_Detail_Nital | 2.34 | +0.98 | +0.48 | -0.59 | +0.35 | 0.86 | +1.33 | accept_fast_after_rescan | +0.98 | 2,3 |
| Q980_9h_AC | AsCast_Detail_Vilella | 0.55 | -4.36 | +1.20 | +1.63 | +3.40 | 3.20 | -0.96 | after_rescan_accept_slow | -3.16 | 0,1 |
| Q980_9h_AC | AsCast_Overview_Nital | 6.51 | -7.05 (bad) | +8.10 | +3.30 | +8.02 | 3.16 | +0.97 | abstain | +1.05 | -2,-5 |
| Q980_9h_AC | AsCast_Overview_Vilella | 0.52 | +1.50 | +0.48 | +0.36 | +1.61 | 0.87 | +3.11 | accept_fast_after_rescan | +1.50 | 0,1 |
| Q980_9h_AC | Q980_0h_WC_Detail_Nital | 0.60 | -0.41 | +0.68 | +0.79 | +0.77 | 0.48 | +0.35 | accept_fast_after_rescan | -0.41 | 0,1 |
| Q980_9h_AC | Q980_0h_WC_Detail_Vilella | 0.27 | -0.74 | +0.29 | +0.20 | +0.20 | 0.16 | -0.54 | accept_fast_after_rescan | -0.74 | 0,1 |
| Q980_9h_AC | Q980_0h_WC_Overview_Nital | 1.17 | +2.08 | -0.20 | -1.61 | -0.84 | 0.49 | +1.24 | accept_fast_after_rescan | +2.08 | -14,-4 |
| Q980_9h_AC | Q980_0h_WC_Overview_Vilella | 0.59 | +1.07 | +0.03 | -0.08 | -0.00 | 0.23 | +1.06 | accept_fast_after_rescan | +1.07 | -2,0 |

Corrected estimate (fast + D), rows reaching the rescan (15): mean |error| 1.28 pp against 2.00 pp for the fast estimate; within 2 SE of the label: 8 of 15.


## 6. Reading (hand-written after the run, 04:39 EST; the design in Part 2 of the log follows the Part 1 rules)

- The rescan catches a shared error only when the slow scan itself reads the field differently by more than the margin. With these starter-only inner models that happens on one of the two shared-error rows, Q980_9h_AC_Overview_Vilella (Delta_full +2.67 pp, D +2.80 pp): a marginal catch, made by 8 of the 12 configurations. The Nital twin is read low by the slow scan too (-4.46 pp); no slow-scan check can see it with these models.
- Like for like (same final estimate), the rescan removes one wrong accept of E12 for about 8 fast-scan units of extra beam per 24 rows (18.6 x against 10.4 x). The cheapest configuration that catches the same row (4x160/paste-0) costs 15.0 x, with 2 false alarms.
- The reader matters more than the layout. Windows z-scored on their own (pool-32) are misread (fidelity 6-7 pp). Pasting the slow window into the fast image works on most fields, but one AsCast Detail Vilella window is still read +13 pp high (+38 to +65 pp with smaller windows), which made the one false alarm.
- Slow-only after the full slow scan has the lower error (1.59 against 2.41 pp) but adds one wrong accept that fused avoids by abstaining (AsCast_Overview_Nital, -5.22 pp).
- The corrected estimate fast + D is the most useful by-product: mean |error| 1.28 against 2.00 pp on the 15 rows reaching the rescan, both bad rows inside 5 pp; its standard error is too small (8 of 15 within 2 SE).
- These rows cannot show the motivating case (models that read the shell on the slow scan): no such inner models exist, and the shell occurs on one specimen only.
