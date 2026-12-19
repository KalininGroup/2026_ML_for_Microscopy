# E16 (post hoc): outer segmenters trained with painted carbide shells

> Post hoc for exactly the fields it is meant to fix (the idea came from the held-out errors); not a clean test. The starter-only models stay the headline. Choices fixed before the run: `logs/e16_choices_before_run.md`.

> E15 is shown only as a third column for reference: a different change (trained with extra PFIB and Zeiss images of the training specimens), not part of E16.

Checks before any E16 number was read: the E12 driver, fed the starter-only inputs, reproduced all 350 saved starter-only E12 sweep numbers; the starter-only numbers named in the design (3.09 pp, -4.69 and -4.00 pp) come out of `results/e1_seeds012`.

## 1. Single-view error on the 12 held-out fields

Each view alone, outer models of seeds 0, 1, 2. MAE: |predicted - reference| area fraction (pp), mean over the fields of a specimen, then over specimens (the starter's `summarize()`), as mean over seeds (min-max). Within 5 pp: field x seed records (of 36). Each cell: **starter-only / E16 / E15**.

| View | MAE (pp), starter-only | MAE (pp), E16 | MAE (pp), E15 | Within 5 pp | IoU | Mean signed (pp) |
|---|---|---|---|---|---|---|
| fast BSE (`bse_low`) | 3.09 (2.43-3.60) | 2.66 (2.21-3.06) | 2.13 (1.85-2.41) | 31/36 / 31/36 / 35/36 | 0.832 / 0.843 / 0.865 | -0.31 / -0.65 / -0.43 |
| slow BSE (`bse_high`) | 1.18 (0.98-1.29) | 1.41 (1.35-1.49) | 1.54 (1.36-1.64) | 36/36 / 34/36 / 36/36 | 0.889 / 0.890 / 0.896 | -0.10 / -0.00 / -0.67 |
| fast SE (`se_low`) | 5.31 (3.25-6.49) | 4.13 (3.30-5.42) | 4.99 (4.00-5.81) | 24/36 / 27/36 / 27/36 | 0.783 / 0.806 / 0.795 | +4.01 / +2.22 / +2.73 |
| slow SE (`se_high`) | 2.19 (1.97-2.43) | 1.91 (1.56-2.45) | 3.03 (1.73-3.72) | 31/36 / 31/36 / 27/36 | 0.871 / 0.882 / 0.858 | +1.96 / +1.60 / +2.71 |

Fast BSE per field, three seeds (pp). Mean signed error and mean |error|, each starter-only / E16 / E15; E16 seed range = max - min of the three E16 fractions.

| Field | Mean signed error | Mean error | E16 seed range |
|---|---|---|---|
| AsCast_Detail_Nital | +6.26 / +0.49 / +2.13 | 6.26 / 4.56 / 4.54 | 11.31 |
| AsCast_Detail_Vilella | -4.04 / -4.47 / -4.23 | 4.04 / 4.47 / 4.23 | 1.53 |
| AsCast_Overview_Nital | +1.97 / +2.55 / -1.98 | 3.07 / 3.57 / 1.98 | 9.49 |
| AsCast_Overview_Vilella | +2.66 / +0.53 / +1.88 | 2.66 / 0.53 / 1.88 | 0.22 |
| Q980_0h_WC_Detail_Nital | +1.03 / +0.97 / +1.02 | 1.03 / 0.97 / 1.02 | 0.61 |
| Q980_0h_WC_Detail_Vilella | +0.30 / +0.21 / +0.45 | 0.30 / 0.21 / 0.45 | 0.32 |
| Q980_0h_WC_Overview_Nital | +1.95 / +2.48 / +1.72 | 1.95 / 2.48 / 1.72 | 0.14 |
| Q980_0h_WC_Overview_Vilella | +1.52 / +1.87 / +1.08 | 1.52 / 1.87 / 1.08 | 0.28 |
| Q980_9h_AC_Detail_Nital | -7.11 / -7.20 / +0.09 | 7.11 / 7.20 / 0.29 | 6.33 |
| Q980_9h_AC_Detail_Vilella | +0.42 / +0.44 / +0.51 | 0.42 / 0.44 / 0.51 | 0.05 |
| Q980_9h_AC_Overview_Nital | -4.69 / -4.18 / -4.66 | 4.69 / 4.18 / 4.66 | 0.57 |
| Q980_9h_AC_Overview_Vilella | -4.00 / -1.47 / -3.21 | 4.00 / 1.47 / 3.21 | 0.44 |

## 2. The E12 rule on the 12 held-out fields

Same rule and τ sweep as E12 (`results/e12_seed_agreement_rule/summary.md`), imported, not copied. τ = 2.5 pp is the named value. Each cell: **starter-only / E16 / E15**.

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 0 / 0 | 0.75 / 0.75 / 0.92 | 1.75 / 1.39 / 1.73 | 2.06 / 1.15 / 1.92 | 9.33 / 9.33 / 7.25 | 4 / 4 / 3 | 2 / 1 / 3 |
| 1.5 | 0 / 0 / 0 | 0.75 / 0.75 / 0.92 | 1.75 / 1.39 / 1.78 | 2.06 / 1.15 / 1.96 | 9.33 / 9.33 / 3.08 | 4 / 4 / 1 | 2 / 1 / 3 |
| 2.0 | 0 / 0 / 0 | 0.92 / 0.92 / 0.92 | 1.97 / 1.71 / 1.78 | 2.05 / 1.79 / 1.96 | 7.25 / 7.25 / 3.08 | 3 / 3 / 1 | 3 / 2 / 3 |
| **2.5** | 0 / 0 / 0 | 1.00 / 0.92 / 0.92 | 1.97 / 1.71 / 1.78 | 1.97 / 1.79 / 1.96 | 7.25 / 7.25 / 3.08 | 3 / 3 / 1 | 3 / 2 / 3 |
| 3.0 | 0 / 0 / 0 | 1.00 / 0.92 / 0.92 | 1.97 / 1.71 / 1.78 | 1.97 / 1.79 / 1.96 | 7.25 / 7.25 / 3.08 | 3 / 3 / 1 | 3 / 2 / 3 |
| 3.5 | 0 / 0 / 0 | 1.00 / 0.92 / 0.92 | 1.97 / 1.71 / 1.78 | 1.97 / 1.79 / 1.96 | 7.25 / 7.25 / 3.08 | 3 / 3 / 1 | 3 / 2 / 3 |
| 4.0 | 0 / 0 / 0 | 1.00 / 0.92 / 0.92 | 1.97 / 1.71 / 1.78 | 1.97 / 1.79 / 1.96 | 7.25 / 7.25 / 3.08 | 3 / 3 / 1 | 3 / 2 / 3 |

Per field at τ = 2.5 pp (starter-only / E16 / E15):

| Field | Fast range (pp) | Decision | Final signed error (pp) |
|---|---|---|---|
| AsCast_Detail_Nital | 4.32 / 11.31 / 10.42 | accept_slow / abstain / abstain | +1.69 / -1.49 / +0.53 |
| AsCast_Detail_Vilella | 1.81 / 1.53 / 0.89 | accept_fast / accept_fast / accept_fast | -4.04 / -4.47 / -4.23 |
| AsCast_Overview_Nital | 6.83 / 9.49 / 1.09 | accept_slow / accept_slow / accept_fast | -1.20 / -2.38 / -1.98 |
| AsCast_Overview_Vilella | 0.33 / 0.22 / 0.47 | accept_fast / accept_fast / accept_fast | +2.66 / +0.53 / +1.88 |
| Q980_0h_WC_Detail_Nital | 0.79 / 0.61 / 0.32 | accept_fast / accept_fast / accept_fast | +1.03 / +0.97 / +1.02 |
| Q980_0h_WC_Detail_Vilella | 0.26 / 0.32 / 0.22 | accept_fast / accept_fast / accept_fast | +0.30 / +0.21 / +0.45 |
| Q980_0h_WC_Overview_Nital | 0.65 / 0.14 / 1.05 | accept_fast / accept_fast / accept_fast | +1.95 / +2.48 / +1.72 |
| Q980_0h_WC_Overview_Vilella | 0.26 / 0.28 / 0.29 | accept_fast / accept_fast / accept_fast | +1.52 / +1.87 / +1.08 |
| Q980_9h_AC_Detail_Nital | 6.43 / 6.33 / 0.58 | accept_slow / accept_slow / accept_fast | +0.14 / +0.06 / +0.09 |
| Q980_9h_AC_Detail_Vilella | 0.03 / 0.05 / 0.09 | accept_fast / accept_fast / accept_fast | +0.42 / +0.44 / +0.51 |
| Q980_9h_AC_Overview_Nital | 0.26 / 0.57 / 0.13 | accept_fast / accept_fast / accept_fast | -4.69 / -4.18 / -4.66 |
| Q980_9h_AC_Overview_Vilella | 0.75 / 0.44 / 0.46 | accept_fast / accept_fast / accept_fast | -4.00 / -1.47 / -3.21 |

E16 near misses (accepted, 3-5 pp off):
- τ = 1.0: Q980_9h_AC_Overview_Nital -4.18 pp (fast)
- τ = 1.5: Q980_9h_AC_Overview_Nital -4.18 pp (fast)
- τ = 2.0: AsCast_Detail_Vilella -4.47 pp (fast); Q980_9h_AC_Overview_Nital -4.18 pp (fast)
- τ = 2.5: AsCast_Detail_Vilella -4.47 pp (fast); Q980_9h_AC_Overview_Nital -4.18 pp (fast)
- τ = 3.0: AsCast_Detail_Vilella -4.47 pp (fast); Q980_9h_AC_Overview_Nital -4.18 pp (fast)
- τ = 3.5: AsCast_Detail_Vilella -4.47 pp (fast); Q980_9h_AC_Overview_Nital -4.18 pp (fast)
- τ = 4.0: AsCast_Detail_Vilella -4.47 pp (fast); Q980_9h_AC_Overview_Nital -4.18 pp (fast)

## 3. Other microscopes (189 images; every instrument unseen by starter-only and E16 models)

Each image predicted only by the three outer models of the fold that held its specimen out; inference as `scripts/other_sem_eval.py`. MAE per seed: mean over the regions of a specimen, then over specimens; shown as mean over seeds (min-max). Within 5 pp: image x seed records. Each cell: **starter-only / E16 / E15**. PFIB and Zeiss were seen by E15 (not by E16).

| SEM | Detector | Dwell | Images | MAE (pp), starter-only | MAE (pp), E16 | MAE (pp), E15 | Within 5 pp |
|---|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | BSE | fast | 12 | 1.55 (1.36-1.70) | 1.65 (1.22-1.96) | 1.75 (1.56-1.95) | 36/36 / 34/36 / 35/36 |
| Helios G4 PFIB CXe | BSE | slow | 12 | 1.13 (1.01-1.21) | 1.26 (1.17-1.32) | 1.29 (1.22-1.38) | 36/36 / 35/36 / 36/36 |
| Helios G4 PFIB CXe | SE | fast | 11 | 2.93 (2.75-3.17) | 3.57 (2.93-4.20) | 4.30 (1.80-5.55) | 27/33 / 23/33 / 27/33 |
| Helios G4 PFIB CXe | SE | slow | 12 | 2.30 (1.87-2.66) | 2.21 (1.58-2.67) | 2.63 (1.97-3.07) | 30/36 / 30/36 / 29/36 |
| Helios G4 PFIB CXe | InLens | fast | 12 | 6.59 (5.49-8.13) | 6.09 (5.18-7.61) | 7.36 (4.00-9.38) | 23/36 / 24/36 / 24/36 |
| Helios G4 PFIB CXe | InLens | slow | 12 | 2.67 (2.26-2.89) | 3.16 (2.91-3.52) | 3.87 (2.10-4.97) | 28/36 / 25/36 / 27/36 |
| Zeiss Gemini | BSE | fast | 12 | 9.70 (5.40-12.71) | 8.12 (6.28-10.76) | 2.58 (2.33-2.80) | 19/36 / 25/36 / 32/36 |
| Zeiss Gemini | BSE | slow | 12 | 2.11 (1.78-2.36) | 2.06 (1.76-2.50) | 1.73 (1.55-1.90) | 31/36 / 32/36 / 32/36 |
| Zeiss Gemini | SE | fast | 12 | 3.08 (2.61-3.44) | 3.51 (2.58-4.29) | 1.76 (1.51-1.90) | 29/36 / 26/36 / 36/36 |
| Zeiss Gemini | SE | slow | 11 | 1.46 (1.06-2.16) | 1.18 (0.99-1.51) | 1.01 (0.55-1.58) | 30/33 / 32/33 / 32/33 |
| Zeiss Gemini | InLens | fast | 12 | 11.80 (10.45-13.15) | 11.90 (10.45-12.76) | 12.01 (10.29-14.10) | 19/36 / 21/36 / 17/36 |
| Zeiss Gemini | InLens | slow | 12 | 5.32 (4.39-7.04) | 5.21 (4.90-5.47) | 5.21 (2.82-7.09) | 22/36 / 24/36 / 23/36 |
| VEGA3 XMH | BSE | fast | 11 | 13.59 (12.43-15.16) | 16.51 (14.66-19.21) | 7.63 (5.58-11.36) | 20/33 / 21/33 / 25/33 |
| VEGA3 XMH | BSE | slow | 12 | 8.70 (7.86-10.01) | 9.22 (7.63-12.23) | 7.72 (7.02-8.96) | 22/36 / 20/36 / 22/36 |
| VEGA3 XMH | SE | fast | 12 | 18.98 (18.38-19.70) | 17.58 (15.46-19.01) | 6.12 (3.92-8.31) | 15/36 / 20/36 / 23/36 |
| VEGA3 XMH | SE | slow | 12 | 8.57 (7.43-9.67) | 8.45 (7.24-10.19) | 9.02 (7.34-10.14) | 19/36 / 19/36 / 18/36 |

| Group | Images | MAE (pp), starter-only | MAE (pp), E16 | MAE (pp), E15 | Within 5 pp |
|---|---|---|---|---|---|
| fast BSE, all instruments | 35 | 7.72 (5.90-8.70) | 8.01 (7.31-8.42) | 3.69 (3.03-4.87) | 75/105 / 80/105 / 92/105 |
| fast BSE, Helios G4 PFIB CXe | 12 | 1.55 (1.36-1.70) | 1.65 (1.22-1.96) | 1.75 (1.56-1.95) | 36/36 / 34/36 / 35/36 |
| fast BSE, Zeiss Gemini | 12 | 9.70 (5.40-12.71) | 8.12 (6.28-10.76) | 2.58 (2.33-2.80) | 19/36 / 25/36 / 32/36 |
| fast BSE, VEGA3 XMH | 11 | 13.59 (12.43-15.16) | 16.51 (14.66-19.21) | 7.63 (5.58-11.36) | 20/33 / 21/33 / 25/33 |
| all 189 | 189 | 6.19 (5.85-6.62) | 6.22 (5.65-6.78) | 4.69 (3.63-5.74) | 406/567 / 411/567 / 438/567 |

E12 two-step rule on the 35 fast BSE images (plain mean over images, as E12). Each cell: **starter-only / E16 / E15**.

All 35:

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 2 / 2 | 0.54 / 0.60 / 0.86 | 5.12 / 5.36 / 3.47 | 1.87 / 5.47 / 2.35 | 8.67 / 8.23 / 4.88 | 20 / 19 / 10 | 5 / 2 / 8 |
| 1.5 | 0 / 2 / 2 | 0.60 / 0.66 / 0.86 | 5.12 / 5.31 / 3.53 | 2.01 / 5.14 / 2.43 | 7.89 / 7.55 / 3.23 | 18 / 17 / 6 | 7 / 2 / 8 |
| 2.0 | 0 / 2 / 2 | 0.69 / 0.71 / 0.86 | 5.14 / 5.30 / 3.54 | 2.09 / 4.96 / 2.44 | 7.55 / 7.21 / 2.79 | 17 / 16 / 5 | 9 / 3 / 9 |
| **2.5** | 0 / 2 / 2 | 0.77 / 0.74 / 0.91 | 5.13 / 5.29 / 3.55 | 2.03 / 4.87 / 2.48 | 7.21 / 6.88 / 2.45 | 16 / 15 / 4 | 9 / 3 / 10 |
| 3.0 | 0 / 2 / 2 | 0.77 / 0.74 / 0.91 | 5.19 / 5.38 / 3.55 | 2.10 / 4.98 / 2.48 | 6.88 / 6.44 / 2.45 | 15 / 14 / 4 | 9 / 4 / 10 |
| 3.5 | 2 / 2 / 2 | 0.83 / 0.77 / 0.94 | 5.18 / 5.38 / 3.54 | 2.39 / 4.81 / 2.51 | 6.54 / 6.44 / 2.02 | 14 / 14 / 3 | 9 / 4 / 11 |
| 4.0 | 3 / 1 / 2 | 0.83 / 0.80 / 0.94 | 5.24 / 5.24 / 3.54 | 2.46 / 4.60 / 2.51 | 5.86 / 5.56 / 2.02 | 12 / 12 / 3 | 9 / 5 / 11 |

Helios G4 PFIB CXe (12 images):

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 0 / 0 | 0.75 / 0.83 / 0.92 | 1.40 / 1.49 / 1.78 | 1.46 / 1.34 / 1.57 | 6.00 / 6.00 / 2.67 | 3 / 3 / 1 | 1 / 0 / 2 |
| 1.5 | 0 / 0 / 0 | 0.75 / 0.83 / 0.92 | 1.40 / 1.47 / 1.78 | 1.46 / 1.32 / 1.57 | 6.00 / 4.33 / 2.67 | 3 / 2 / 1 | 1 / 0 / 2 |
| 2.0 | 0 / 0 / 0 | 0.83 / 0.83 / 0.92 | 1.40 / 1.47 / 1.78 | 1.37 / 1.32 / 1.57 | 6.00 / 4.33 / 2.67 | 3 / 2 / 1 | 1 / 0 / 2 |
| **2.5** | 0 / 0 / 0 | 1.00 / 0.83 / 0.92 | 1.37 / 1.47 / 1.78 | 1.37 / 1.32 / 1.57 | 4.33 / 4.33 / 2.67 | 2 / 2 / 1 | 1 / 0 / 2 |
| 3.0 | 0 / 0 / 0 | 1.00 / 0.83 / 0.92 | 1.53 / 1.47 / 1.78 | 1.53 / 1.32 / 1.57 | 2.67 / 4.33 / 2.67 | 1 / 2 / 1 | 1 / 0 / 2 |
| 3.5 | 0 / 0 / 0 | 1.00 / 0.92 / 1.00 | 1.50 / 1.47 / 1.78 | 1.50 / 1.24 / 1.78 | 1.00 / 4.33 / 2.67 | 0 / 2 / 1 | 1 / 0 / 3 |
| 4.0 | 0 / 0 / 0 | 1.00 / 0.92 / 1.00 | 1.50 / 1.47 / 1.78 | 1.50 / 1.24 / 1.78 | 1.00 / 4.33 / 2.67 | 0 / 2 / 1 | 1 / 0 / 3 |

Zeiss Gemini (12 images):

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 1 / 1 | 0.42 / 0.67 / 0.92 | 3.95 / 3.56 / 2.44 | 2.05 / 2.40 / 2.25 | 6.82 / 6.17 / 4.23 | 9 / 8 / 5 | 2 / 2 / 2 |
| 1.5 | 0 / 1 / 1 | 0.58 / 0.67 / 0.92 | 3.92 / 3.56 / 2.59 | 2.37 / 2.40 / 2.42 | 6.17 / 6.17 / 2.29 | 8 / 8 / 2 | 4 / 2 / 2 |
| 2.0 | 0 / 1 / 1 | 0.58 / 0.67 / 0.92 | 3.92 / 3.56 / 2.62 | 2.37 / 2.40 / 2.44 | 6.17 / 6.17 / 1.65 | 8 / 8 / 1 | 4 / 2 / 3 |
| **2.5** | 0 / 1 / 1 | 0.58 / 0.67 / 1.00 | 3.92 / 3.56 / 2.62 | 2.37 / 2.40 / 2.62 | 6.17 / 6.17 / 1.65 | 8 / 8 / 1 | 4 / 2 / 4 |
| 3.0 | 0 / 1 / 1 | 0.58 / 0.67 / 1.00 | 3.92 / 3.81 / 2.62 | 2.37 / 2.78 / 2.62 | 6.17 / 5.53 / 1.65 | 8 / 7 / 1 | 4 / 3 / 4 |
| 3.5 | 2 / 1 / 1 | 0.75 / 0.67 / 1.00 | 3.92 / 3.81 / 2.57 | 3.28 / 2.78 / 2.57 | 6.17 / 5.53 / 1.00 | 8 / 7 / 0 | 4 / 3 / 4 |
| 4.0 | 2 / 0 / 1 | 0.75 / 0.75 / 1.00 | 3.92 / 3.41 / 2.57 | 3.28 / 2.34 / 2.57 | 6.17 / 4.23 / 1.00 | 8 / 5 / 0 | 4 / 4 / 4 |

VEGA3 XMH (11 images):

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 1 / 1 | 0.45 / 0.27 / 0.73 | 10.46 / 11.56 / 6.44 | 2.43 / 27.39 / 3.56 | 23.73 / 23.73 / 12.36 | 8 / 8 / 4 | 2 / 0 / 4 |
| 1.5 | 0 / 1 / 1 | 0.45 / 0.45 / 0.73 | 10.49 / 11.41 / 6.47 | 2.49 / 17.14 / 3.61 | 20.89 / 20.89 / 9.52 | 7 / 7 / 3 | 2 / 0 / 4 |
| 2.0 | 0 / 1 / 1 | 0.64 / 0.64 / 0.73 | 10.57 / 11.36 / 6.47 | 2.82 / 13.09 / 3.61 | 18.05 / 18.05 / 9.52 | 6 / 6 / 3 | 4 / 1 / 4 |
| **2.5** | 0 / 1 / 1 | 0.73 / 0.73 / 0.82 | 10.57 / 11.36 / 6.51 | 2.73 / 11.76 / 3.41 | 18.05 / 15.20 / 6.68 | 6 / 5 / 2 | 4 / 1 / 4 |
| 3.0 | 0 / 1 / 1 | 0.73 / 0.73 / 0.82 | 10.57 / 11.36 / 6.51 | 2.73 / 11.76 / 3.41 | 18.05 / 15.20 / 6.68 | 6 / 5 / 2 | 4 / 1 / 4 |
| 3.5 | 0 / 1 / 1 | 0.73 / 0.73 / 0.82 | 10.57 / 11.36 / 6.51 | 2.73 / 11.76 / 3.41 | 18.05 / 15.20 / 6.68 | 6 / 5 / 2 | 4 / 1 / 4 |
| 4.0 | 1 / 1 / 1 | 0.73 / 0.73 / 0.82 | 10.75 / 11.36 / 6.51 | 2.98 / 11.76 / 3.41 | 12.36 / 15.20 / 6.68 | 4 / 5 / 2 | 4 / 1 / 4 |

E16 wrong accepts on the fast BSE images, every τ:
- τ = 1.0: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow)
- τ = 1.5: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow)
- τ = 2.0: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow)
- τ = 2.5: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow)
- τ = 3.0: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow)
- τ = 3.5: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow)
- τ = 4.0: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast)

## 4. Diagnosis on the two Q980_9h_AC Overviews

As the note that led to E16 (pilot `shell.py`): the labelled carbide is split into light and dark by a two-component Gaussian mixture on the smoothed slow BSE image; interior = label eroded by a 9 x 9 ellipse. Missed = share of that interior the fast BSE maps (three seeds averaged) do not call carbide. Errors: three-seed mean signed (pp). Each cell: **starter-only / E16 / E15** (E15 maps were not kept: n/a).

| Overview | Light interior missed, fast (%) | Dark interior missed, fast (%) | Light interior missed, slow (%) | Fast BSE error (pp) | Slow BSE error (pp) |
|---|---|---|---|---|---|
| Q980_9h_AC_Overview_Nital | 81.3 / 77.8 / n/a | 4.1 / 3.8 / n/a | 65.8 / 21.9 / n/a | -4.69 / -4.18 / n/a | -3.22 / -0.38 / n/a |
| Q980_9h_AC_Overview_Vilella | 37.7 / 11.6 / n/a | 0.6 / 0.3 / n/a | 7.2 / 3.6 / n/a | -4.00 / -1.47 / n/a | -1.43 / -0.92 / n/a |

## 5. Harm check on AsCast and Q980_0h_WC (no shell seen)

Signed error, mean over seeds 0-2 (pp); positive = more carbide called than labelled, which painted shells could cause near carbides. Each cell: **starter-only / E16 / E15**.

| Field | Fast BSE | Slow BSE |
|---|---|---|
| AsCast_Detail_Nital | +6.26 / +0.49 / +2.13 | -1.21 / -2.45 / -0.14 |
| AsCast_Detail_Vilella | -4.04 / -4.47 / -4.23 | +1.20 / +2.59 / -4.10 |
| AsCast_Overview_Nital | +1.97 / +2.55 / -1.98 | -1.77 / -3.59 / -2.53 |
| AsCast_Overview_Vilella | +2.66 / +0.53 / +1.88 | +0.85 / +0.17 / +0.06 |
| Q980_0h_WC_Detail_Nital | +1.03 / +0.97 / +1.02 | +0.97 / +0.90 / +1.21 |
| Q980_0h_WC_Detail_Vilella | +0.30 / +0.21 / +0.45 | +0.04 / -0.07 / +0.16 |
| Q980_0h_WC_Overview_Nital | +1.95 / +2.48 / +1.72 | +1.81 / +1.99 / +1.13 |
| Q980_0h_WC_Overview_Vilella | +1.52 / +1.87 / +1.08 | +1.03 / +1.28 / +0.44 |
| **AsCast, 4 fields** | +1.71 / -0.23 / -0.55 | -0.23 / -0.82 / -1.68 |
| **Q980_0h_WC, 4 fields** | +1.20 / +1.38 / +1.07 | +0.96 / +1.03 / +0.73 |

---
Written 2026-12-16T02:17:43-05:00 by `scripts/e16_summary.py`.
