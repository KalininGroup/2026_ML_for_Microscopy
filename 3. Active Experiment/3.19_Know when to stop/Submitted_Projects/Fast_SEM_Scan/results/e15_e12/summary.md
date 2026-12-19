# E15 (post hoc): the E12 seed-agreement rule on models trained with extra images

Choices fixed before the run: `logs/e15_choices_before_run.md`. Same rule and τ sweep as E12 (`results/e12_seed_agreement_rule/summary.md`), imported from `scripts/e12_seed_agreement_rule.py`; only the nine outer models differ (trained with the fold's extra PFIB and Zeiss images, never a view of the held-out specimen). Every cell shows **starter-only / E15**. The starter-only numbers stay the headline.

Check before any E15 number was tabulated: this driver, fed the starter-only inputs, reproduced all 350 saved starter-only E12 sweep numbers (12 fields and other microscopes).

## 12 held-out fields: τ sweep

| τ (pp) | Wrong accepts, starter-only / E15 | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 0 | 0.75 / 0.92 | 1.75 / 1.73 | 2.06 / 1.92 | 9.33 / 7.25 | 4 / 3 | 2 / 3 |
| 1.5 | 0 / 0 | 0.75 / 0.92 | 1.75 / 1.78 | 2.06 / 1.96 | 9.33 / 3.08 | 4 / 1 | 2 / 3 |
| 2.0 | 0 / 0 | 0.92 / 0.92 | 1.97 / 1.78 | 2.05 / 1.96 | 7.25 / 3.08 | 3 / 1 | 3 / 3 |
| **2.5** | 0 / 0 | 1.00 / 0.92 | 1.97 / 1.78 | 1.97 / 1.96 | 7.25 / 3.08 | 3 / 1 | 3 / 3 |
| 3.0 | 0 / 0 | 1.00 / 0.92 | 1.97 / 1.78 | 1.97 / 1.96 | 7.25 / 3.08 | 3 / 1 | 3 / 3 |
| 3.5 | 0 / 0 | 1.00 / 0.92 | 1.97 / 1.78 | 1.97 / 1.96 | 7.25 / 3.08 | 3 / 1 | 3 / 3 |
| 4.0 | 0 / 0 | 1.00 / 0.92 | 1.97 / 1.78 | 1.97 / 1.96 | 7.25 / 3.08 | 3 / 1 | 3 / 3 |

At τ = 2.5 pp, E15: 0 wrong accepts, coverage 0.92, error 1.78 pp (all fields), raw beam 3.08 x fast, 1 slow scan. Largest accepted error: 4.66 pp (Q980_9h_AC_Overview_Nital, fast).

## 12 held-out fields, per field, τ = 2.5 pp

| Field | Fast range (pp), starter-only / E15 | Decision, starter-only / E15 | Final error (pp), starter-only / E15 |
|---|---|---|---|
| AsCast_Detail_Nital | 4.32 / 10.42 | accept_slow / abstain | +1.69 / +0.53 |
| AsCast_Detail_Vilella | 1.81 / 0.89 | accept_fast / accept_fast | -4.04 / -4.23 |
| AsCast_Overview_Nital | 6.83 / 1.09 | accept_slow / accept_fast | -1.20 / -1.98 |
| AsCast_Overview_Vilella | 0.33 / 0.47 | accept_fast / accept_fast | +2.66 / +1.88 |
| Q980_0h_WC_Detail_Nital | 0.79 / 0.32 | accept_fast / accept_fast | +1.03 / +1.02 |
| Q980_0h_WC_Detail_Vilella | 0.26 / 0.22 | accept_fast / accept_fast | +0.30 / +0.45 |
| Q980_0h_WC_Overview_Nital | 0.65 / 1.05 | accept_fast / accept_fast | +1.95 / +1.72 |
| Q980_0h_WC_Overview_Vilella | 0.26 / 0.29 | accept_fast / accept_fast | +1.52 / +1.08 |
| Q980_9h_AC_Detail_Nital | 6.43 / 0.58 | accept_slow / accept_fast | +0.14 / +0.09 |
| Q980_9h_AC_Detail_Vilella | 0.03 / 0.09 | accept_fast / accept_fast | +0.42 / +0.51 |
| Q980_9h_AC_Overview_Nital | 0.26 / 0.13 | accept_fast / accept_fast | -4.69 / -4.66 |
| Q980_9h_AC_Overview_Vilella | 0.75 / 0.46 | accept_fast / accept_fast | -4.00 / -3.21 |

Near misses (accepted, 3-5 pp off), E15:
- τ = 1.0: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)
- τ = 1.5: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)
- τ = 2.0: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)
- τ = 2.5: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)
- τ = 3.0: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)
- τ = 3.5: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)
- τ = 4.0: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)

## Other microscopes: fast BSE images, two-step rule (35 images)

Plain mean over images, as E12. PFIB and Zeiss are no longer new instruments for E15 (seen on the training specimens); each image is still of a specimen its models never saw. **VEGA3 is the only unseen instrument.**

All 35:

| τ (pp) | Wrong accepts, starter-only / E15 | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 2 | 0.54 / 0.86 | 5.12 / 3.47 | 1.87 / 2.35 | 8.67 / 4.88 | 20 / 10 | 5 / 8 |
| 1.5 | 0 / 2 | 0.60 / 0.86 | 5.12 / 3.53 | 2.01 / 2.43 | 7.89 / 3.23 | 18 / 6 | 7 / 8 |
| 2.0 | 0 / 2 | 0.69 / 0.86 | 5.14 / 3.54 | 2.09 / 2.44 | 7.55 / 2.79 | 17 / 5 | 9 / 9 |
| **2.5** | 0 / 2 | 0.77 / 0.91 | 5.13 / 3.55 | 2.03 / 2.48 | 7.21 / 2.45 | 16 / 4 | 9 / 10 |
| 3.0 | 0 / 2 | 0.77 / 0.91 | 5.19 / 3.55 | 2.10 / 2.48 | 6.88 / 2.45 | 15 / 4 | 9 / 10 |
| 3.5 | 2 / 2 | 0.83 / 0.94 | 5.18 / 3.54 | 2.39 / 2.51 | 6.54 / 2.02 | 14 / 3 | 9 / 11 |
| 4.0 | 3 / 2 | 0.83 / 0.94 | 5.24 / 3.54 | 2.46 / 2.51 | 5.86 / 2.02 | 12 / 3 | 9 / 11 |

VEGA3 only (11 images, unseen instrument):

| τ (pp) | Wrong accepts, starter-only / E15 | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 1 | 0.45 / 0.73 | 10.46 / 6.44 | 2.43 / 3.56 | 23.73 / 12.36 | 8 / 4 | 2 / 4 |
| 1.5 | 0 / 1 | 0.45 / 0.73 | 10.49 / 6.47 | 2.49 / 3.61 | 20.89 / 9.52 | 7 / 3 | 2 / 4 |
| 2.0 | 0 / 1 | 0.64 / 0.73 | 10.57 / 6.47 | 2.82 / 3.61 | 18.05 / 9.52 | 6 / 3 | 4 / 4 |
| **2.5** | 0 / 1 | 0.73 / 0.82 | 10.57 / 6.51 | 2.73 / 3.41 | 18.05 / 6.68 | 6 / 2 | 4 / 4 |
| 3.0 | 0 / 1 | 0.73 / 0.82 | 10.57 / 6.51 | 2.73 / 3.41 | 18.05 / 6.68 | 6 / 2 | 4 / 4 |
| 3.5 | 0 / 1 | 0.73 / 0.82 | 10.57 / 6.51 | 2.73 / 3.41 | 18.05 / 6.68 | 6 / 2 | 4 / 4 |
| 4.0 | 1 / 1 | 0.73 / 0.82 | 10.75 / 6.51 | 2.98 / 3.41 | 12.36 / 6.68 | 4 / 2 | 4 / 4 |

PFIB + Zeiss (24 images, seen instruments, new specimen):

| τ (pp) | Wrong accepts, starter-only / E15 | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 1 | 0.58 / 0.92 | 2.67 / 2.11 | 1.67 / 1.91 | 6.63 / 3.87 | 12 / 6 | 3 / 4 |
| 1.5 | 0 / 1 | 0.67 / 0.92 | 2.66 / 2.19 | 1.86 / 2.00 | 6.13 / 2.38 | 11 / 3 | 5 / 4 |
| 2.0 | 0 / 1 | 0.71 / 0.92 | 2.66 / 2.20 | 1.78 / 2.01 | 6.13 / 1.88 | 11 / 2 | 5 / 5 |
| **2.5** | 0 / 1 | 0.79 / 0.96 | 2.64 / 2.20 | 1.74 / 2.12 | 5.75 / 1.88 | 10 / 2 | 5 / 6 |
| 3.0 | 0 / 1 | 0.79 / 0.96 | 2.72 / 2.20 | 1.84 / 2.12 | 5.36 / 1.88 | 9 / 2 | 5 / 6 |
| 3.5 | 2 / 1 | 0.88 / 1.00 | 2.71 / 2.18 | 2.26 / 2.18 | 4.98 / 1.38 | 8 / 1 | 5 / 7 |
| 4.0 | 2 / 1 | 0.88 / 1.00 | 2.71 / 2.18 | 2.26 / 2.18 | 4.98 / 1.38 | 8 / 1 | 5 / 7 |

Per instrument, τ = 2.5 pp (starter-only / E15):

| Instrument | Images | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam | Slow scans |
|---|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | 12 | 0 / 0 | 1.00 / 0.92 | 1.37 / 1.78 | 1.37 / 1.57 | 4.33 / 2.67 | 2 / 1 |
| Zeiss Gemini | 12 | 0 / 1 | 0.58 / 1.00 | 3.92 / 2.62 | 2.37 / 2.62 | 6.17 / 1.65 | 8 / 1 |
| VEGA3 XMH (unseen) | 11 | 0 / 1 | 0.73 / 0.82 | 10.57 / 6.51 | 2.73 / 3.41 | 18.05 / 6.68 | 6 / 2 |

E15 wrong accepts on the fast BSE images, every τ:
- τ = 1.0: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.44 pp (after slow)
- τ = 1.5: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast)
- τ = 2.0: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast)
- τ = 2.5: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast)
- τ = 3.0: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast)
- τ = 3.5: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast)
- τ = 4.0: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast)

Largest accepted error on the fast BSE images at τ = 2.5 pp: 7.90 pp (files 186+185, VEGA3 XMH, Q980_9h_AC_Overview_Vilella).

## Other microscopes: each image on its own, step 1 only (E15)

| τ (pp) | Set | Images | Outside 5 pp | Accepted within | Wrong accepts | Not accepted within | Not accepted outside | Coverage |
|---|---|---|---|---|---|---|---|---|
| 1.0 | fast BSE (35) | 35 | 3 | 24 | 1 | 8 | 2 | 0.71 |
| 1.0 | fast BSE, VEGA3 (11) | 11 | 2 | 6 | 1 | 3 | 1 | 0.64 |
| 1.0 | all BSE, fast and slow (71) | 71 | 9 | 46 | 2 | 16 | 7 | 0.68 |
| 1.0 | all detectors (189) | 189 | 42 | 108 | 5 | 39 | 37 | 0.60 |
| 1.5 | fast BSE (35) | 35 | 3 | 27 | 2 | 5 | 1 | 0.83 |
| 1.5 | fast BSE, VEGA3 (11) | 11 | 2 | 7 | 1 | 2 | 1 | 0.73 |
| 1.5 | all BSE, fast and slow (71) | 71 | 9 | 52 | 4 | 10 | 5 | 0.79 |
| 1.5 | all detectors (189) | 189 | 42 | 121 | 8 | 26 | 34 | 0.68 |
| 2.0 | fast BSE (35) | 35 | 3 | 28 | 2 | 4 | 1 | 0.86 |
| 2.0 | fast BSE, VEGA3 (11) | 11 | 2 | 7 | 1 | 2 | 1 | 0.73 |
| 2.0 | all BSE, fast and slow (71) | 71 | 9 | 55 | 4 | 7 | 5 | 0.83 |
| 2.0 | all detectors (189) | 189 | 42 | 126 | 8 | 21 | 34 | 0.71 |
| 2.5 | fast BSE (35) | 35 | 3 | 29 | 2 | 3 | 1 | 0.89 |
| 2.5 | fast BSE, VEGA3 (11) | 11 | 2 | 8 | 1 | 1 | 1 | 0.82 |
| 2.5 | all BSE, fast and slow (71) | 71 | 9 | 56 | 5 | 6 | 4 | 0.86 |
| 2.5 | all detectors (189) | 189 | 42 | 128 | 9 | 19 | 33 | 0.72 |
| 3.0 | fast BSE (35) | 35 | 3 | 29 | 2 | 3 | 1 | 0.89 |
| 3.0 | fast BSE, VEGA3 (11) | 11 | 2 | 8 | 1 | 1 | 1 | 0.82 |
| 3.0 | all BSE, fast and slow (71) | 71 | 9 | 57 | 5 | 5 | 4 | 0.87 |
| 3.0 | all detectors (189) | 189 | 42 | 130 | 9 | 17 | 33 | 0.74 |
| 3.5 | fast BSE (35) | 35 | 3 | 30 | 2 | 2 | 1 | 0.91 |
| 3.5 | fast BSE, VEGA3 (11) | 11 | 2 | 8 | 1 | 1 | 1 | 0.82 |
| 3.5 | all BSE, fast and slow (71) | 71 | 9 | 59 | 5 | 3 | 4 | 0.90 |
| 3.5 | all detectors (189) | 189 | 42 | 133 | 10 | 14 | 32 | 0.76 |
| 4.0 | fast BSE (35) | 35 | 3 | 30 | 2 | 2 | 1 | 0.91 |
| 4.0 | fast BSE, VEGA3 (11) | 11 | 2 | 8 | 1 | 1 | 1 | 0.82 |
| 4.0 | all BSE, fast and slow (71) | 71 | 9 | 59 | 5 | 3 | 4 | 0.90 |
| 4.0 | all detectors (189) | 189 | 42 | 135 | 12 | 12 | 30 | 0.78 |

Not rerun: E12's inner cross-fit rows (they use inner models; E15 trains none).

## Files

- `heldout.csv`: per seed, the fast and fused estimates of the 12 fields (the E15 equivalent of `results/e3/heldout.csv`, which is not touched).
- `main_fields_rows.csv`, `other_sem_fast_bse_rows.csv`, `other_sem_single_step_rows.csv`, `sweep.csv`: as in E12.
- `check.md`: the separate pandas recomputation of the headline (`scripts/e15_check.py`).

---
Written 2026-12-15T17:55:09-05:00 by `scripts/e15_summary.py`.
