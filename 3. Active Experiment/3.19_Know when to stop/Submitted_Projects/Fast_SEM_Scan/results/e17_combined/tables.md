# E17 (post hoc): extra images and painted shells together

> Post hoc on all 12 fields and all other-microscope images (E15 and E16 had been seen): a description, not a test. The starter-only models stay the headline. Choices fixed before any E17 number: `logs/e17_choices_before_run.md`.

Checks before any E17 number was read: the E12 driver reproduced all 350 saved starter-only E12 sweep numbers, and the saved E15 (490) and E16 (490) sweep numbers from their saved fractions; the two numbers the reading names come out of the saved rows (E15 fast BSE 2.1321 pp, E16 slow BSE 1.4100 pp). The evaluation code reproduced a starter-only model's fractions first (`starter_check.md`).

## 1. Single-view error on the 12 held-out fields

Each view alone, outer models of seeds 0, 1, 2. MAE: |predicted - reference| area fraction (pp), mean over the fields of a specimen, then over specimens (the starter's `summarize()`), as mean over seeds (min-max). Within 5 pp: field x seed records (of 36). Mean signed and IoU: mean over the 36 records. Each cell: **starter-only / E15 / E16 / E17**.

| View | MAE (pp), starter-only | MAE (pp), E15 | MAE (pp), E16 | MAE (pp), E17 | Within 5 pp | IoU | Mean signed (pp) |
|---|---|---|---|---|---|---|---|
| fast BSE (`bse_low`) | 3.09 (2.43-3.60) | 2.13 (1.85-2.41) | 2.66 (2.21-3.06) | 2.09 (1.63-2.45) | 31 / 35 / 31 / 34 | 0.832 / 0.865 / 0.843 / 0.862 | -0.31 / -0.43 / -0.65 / +0.44 |
| slow BSE (`bse_high`) | 1.18 (0.98-1.29) | 1.54 (1.36-1.64) | 1.41 (1.35-1.49) | 1.32 (1.24-1.44) | 36 / 36 / 34 / 36 | 0.889 / 0.896 / 0.890 / 0.901 | -0.10 / -0.67 / -0.00 / -0.71 |
| fast SE (`se_low`) | 5.31 (3.25-6.49) | 4.99 (4.00-5.81) | 4.13 (3.30-5.42) | 3.93 (3.39-4.50) | 24 / 27 / 27 / 31 | 0.783 / 0.795 / 0.806 / 0.818 | +4.01 / +2.73 / +2.22 / +1.90 |
| slow SE (`se_high`) | 2.19 (1.97-2.43) | 3.03 (1.73-3.72) | 1.91 (1.56-2.45) | 1.60 (1.27-1.91) | 31 / 27 / 31 / 33 | 0.871 / 0.858 / 0.882 / 0.884 | +1.96 / +2.71 / +1.60 / +1.31 |

Fast BSE per field, three seeds (pp): mean signed error and mean |error|, each starter-only / E15 / E16 / E17; E17 seed range = max - min of the three E17 fractions.

| Field | Mean signed error | Mean error | E17 seed range |
|---|---|---|---|
| AsCast_Detail_Nital | +6.26 / +2.13 / +0.49 / +4.21 | 6.26 / 4.54 / 4.56 / 4.21 | 6.42 |
| AsCast_Detail_Vilella | -4.04 / -4.23 / -4.47 / -4.70 | 4.04 / 4.23 / 4.47 / 4.70 | 0.52 |
| AsCast_Overview_Nital | +1.97 / -1.98 / +2.55 / +3.33 | 3.07 / 1.98 / 3.57 / 3.33 | 2.69 |
| AsCast_Overview_Vilella | +2.66 / +1.88 / +0.53 / +0.93 | 2.66 / 1.88 / 0.53 / 0.93 | 0.15 |
| Q980_0h_WC_Detail_Nital | +1.03 / +1.02 / +0.97 / +1.26 | 1.03 / 1.02 / 0.97 / 1.26 | 0.42 |
| Q980_0h_WC_Detail_Vilella | +0.30 / +0.45 / +0.21 / +0.33 | 0.30 / 0.45 / 0.21 / 0.33 | 0.08 |
| Q980_0h_WC_Overview_Nital | +1.95 / +1.72 / +2.48 / +2.69 | 1.95 / 1.72 / 2.48 / 2.69 | 1.33 |
| Q980_0h_WC_Overview_Vilella | +1.52 / +1.08 / +1.87 / +1.44 | 1.52 / 1.08 / 1.87 / 1.44 | 0.81 |
| Q980_9h_AC_Detail_Nital | -7.11 / +0.09 / -7.20 / +0.46 | 7.11 / 0.29 / 7.20 / 0.46 | 0.56 |
| Q980_9h_AC_Detail_Vilella | +0.42 / +0.51 / +0.44 / +0.51 | 0.42 / 0.51 / 0.44 / 0.51 | 0.06 |
| Q980_9h_AC_Overview_Nital | -4.69 / -4.66 / -4.18 / -3.79 | 4.69 / 4.66 / 4.18 / 3.79 | 0.93 |
| Q980_9h_AC_Overview_Vilella | -4.00 / -3.21 / -1.47 / -1.40 | 4.00 / 3.21 / 1.47 / 1.40 | 0.20 |

## 2. The E12 rule on the 12 held-out fields

Same rule and τ sweep as E12 (`results/e12_seed_agreement_rule/summary.md`), imported, not copied. τ = 2.5 pp is the named value. Each cell: **starter-only / E15 / E16 / E17**.

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 0 / 0 / 0 | 0.75 / 0.92 / 0.75 / 0.92 | 1.75 / 1.73 / 1.39 / 1.61 | 2.06 / 1.92 / 1.15 / 1.81 | 9.33 / 7.25 / 9.33 / 7.25 | 4 / 3 / 4 / 3 | 2 / 3 / 1 / 2 |
| 1.5 | 0 / 0 / 0 / 0 | 0.75 / 0.92 / 0.75 / 0.92 | 1.75 / 1.78 / 1.39 / 1.73 | 2.06 / 1.96 / 1.15 / 1.93 | 9.33 / 3.08 / 9.33 / 5.17 | 4 / 1 / 4 / 2 | 2 / 3 / 1 / 2 |
| 2.0 | 0 / 0 / 0 / 0 | 0.92 / 0.92 / 0.92 / 0.92 | 1.97 / 1.78 / 1.71 / 1.73 | 2.05 / 1.96 / 1.79 / 1.93 | 7.25 / 3.08 / 7.25 / 5.17 | 3 / 1 / 3 / 2 | 3 / 3 / 2 / 2 |
| **2.5** | 0 / 0 / 0 / 0 | 1.00 / 0.92 / 0.92 / 0.92 | 1.97 / 1.78 / 1.71 / 1.73 | 1.97 / 1.96 / 1.79 / 1.93 | 7.25 / 3.08 / 7.25 / 5.17 | 3 / 1 / 3 / 2 | 3 / 3 / 2 / 2 |
| 3.0 | 0 / 0 / 0 / 0 | 1.00 / 0.92 / 0.92 / 0.92 | 1.97 / 1.78 / 1.71 / 1.78 | 1.97 / 1.96 / 1.79 / 1.99 | 7.25 / 3.08 / 7.25 / 3.08 | 3 / 1 / 3 / 1 | 3 / 3 / 2 / 3 |
| 3.5 | 0 / 0 / 0 / 0 | 1.00 / 0.92 / 0.92 / 0.92 | 1.97 / 1.78 / 1.71 / 1.78 | 1.97 / 1.96 / 1.79 / 1.99 | 7.25 / 3.08 / 7.25 / 3.08 | 3 / 1 / 3 / 1 | 3 / 3 / 2 / 3 |
| 4.0 | 0 / 0 / 0 / 0 | 1.00 / 0.92 / 0.92 / 0.92 | 1.97 / 1.78 / 1.71 / 1.78 | 1.97 / 1.96 / 1.79 / 1.99 | 7.25 / 3.08 / 7.25 / 3.08 | 3 / 1 / 3 / 1 | 3 / 3 / 2 / 3 |

Per field at τ = 2.5 pp (starter-only / E15 / E16 / E17):

| Field | Fast range (pp) | Decision | Final signed error (pp) |
|---|---|---|---|
| AsCast_Detail_Nital | 4.32 / 10.42 / 11.31 / 6.42 | accept_slow / abstain / abstain / abstain | +1.69 / +0.53 / -1.49 / +0.48 |
| AsCast_Detail_Vilella | 1.81 / 0.89 / 1.53 / 0.52 | accept_fast / accept_fast / accept_fast / accept_fast | -4.04 / -4.23 / -4.47 / -4.70 |
| AsCast_Overview_Nital | 6.83 / 1.09 / 9.49 / 2.69 | accept_slow / accept_fast / accept_slow / accept_slow | -1.20 / -1.98 / -2.38 / -2.80 |
| AsCast_Overview_Vilella | 0.33 / 0.47 / 0.22 / 0.15 | accept_fast / accept_fast / accept_fast / accept_fast | +2.66 / +1.88 / +0.53 / +0.93 |
| Q980_0h_WC_Detail_Nital | 0.79 / 0.32 / 0.61 / 0.42 | accept_fast / accept_fast / accept_fast / accept_fast | +1.03 / +1.02 / +0.97 / +1.26 |
| Q980_0h_WC_Detail_Vilella | 0.26 / 0.22 / 0.32 / 0.08 | accept_fast / accept_fast / accept_fast / accept_fast | +0.30 / +0.45 / +0.21 / +0.33 |
| Q980_0h_WC_Overview_Nital | 0.65 / 1.05 / 0.14 / 1.33 | accept_fast / accept_fast / accept_fast / accept_fast | +1.95 / +1.72 / +2.48 / +2.69 |
| Q980_0h_WC_Overview_Vilella | 0.26 / 0.29 / 0.28 / 0.81 | accept_fast / accept_fast / accept_fast / accept_fast | +1.52 / +1.08 / +1.87 / +1.44 |
| Q980_9h_AC_Detail_Nital | 6.43 / 0.58 / 6.33 / 0.56 | accept_slow / accept_fast / accept_slow / accept_fast | +0.14 / +0.09 / +0.06 / +0.46 |
| Q980_9h_AC_Detail_Vilella | 0.03 / 0.09 / 0.05 / 0.06 | accept_fast / accept_fast / accept_fast / accept_fast | +0.42 / +0.51 / +0.44 / +0.51 |
| Q980_9h_AC_Overview_Nital | 0.26 / 0.13 / 0.57 / 0.93 | accept_fast / accept_fast / accept_fast / accept_fast | -4.69 / -4.66 / -4.18 / -3.79 |
| Q980_9h_AC_Overview_Vilella | 0.75 / 0.46 / 0.44 / 0.20 | accept_fast / accept_fast / accept_fast / accept_fast | -4.00 / -3.21 / -1.47 / -1.40 |

Largest accepted error at τ = 2.5 pp (starter-only / E15 / E16 / E17): 4.69 / 4.66 / 4.47 / 4.70 pp.

Wrong accepts on the 12 fields, every set and every τ:
- starter-only: none at any τ
- E15: none at any τ
- E16: none at any τ
- E17: none at any τ

Near misses (accepted, 3-5 pp off) at τ = 2.5 pp:
- starter-only: AsCast_Detail_Vilella -4.04 pp (fast); Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)
- E15: AsCast_Detail_Vilella -4.23 pp (fast); Q980_9h_AC_Overview_Nital -4.66 pp (fast); Q980_9h_AC_Overview_Vilella -3.21 pp (fast)
- E16: AsCast_Detail_Vilella -4.47 pp (fast); Q980_9h_AC_Overview_Nital -4.18 pp (fast)
- E17: AsCast_Detail_Vilella -4.70 pp (fast); Q980_9h_AC_Overview_Nital -3.79 pp (fast)

## 3. Other microscopes (189 images)

Each image predicted only by the three outer models of the fold that held its specimen out; inference as `scripts/other_sem_eval.py`. MAE per seed: mean over the regions of a specimen, then over specimens; shown as mean over seeds (min-max). Within 5 pp: image x seed records. Each cell: **starter-only / E15 / E16 / E17**. PFIB and Zeiss were seen in training by E15 and E17 (images of the training specimens only), never by starter-only or E16. VEGA3 was seen by no model set.

| SEM | Detector | Dwell | Images | MAE (pp), starter-only | MAE (pp), E15 | MAE (pp), E16 | MAE (pp), E17 | Within 5 pp |
|---|---|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | BSE | fast | 12 | 1.55 (1.36-1.70) | 1.75 (1.56-1.95) | 1.65 (1.22-1.96) | 1.80 (1.74-1.84) | 36/36 / 35/36 / 34/36 / 33/36 |
| Helios G4 PFIB CXe | BSE | slow | 12 | 1.13 (1.01-1.21) | 1.29 (1.22-1.38) | 1.26 (1.17-1.32) | 1.27 (1.09-1.38) | 36/36 / 36/36 / 35/36 / 34/36 |
| Helios G4 PFIB CXe | SE | fast | 11 | 2.93 (2.75-3.17) | 4.30 (1.80-5.55) | 3.57 (2.93-4.20) | 2.53 (2.30-2.77) | 27/33 / 27/33 / 23/33 / 27/33 |
| Helios G4 PFIB CXe | SE | slow | 12 | 2.30 (1.87-2.66) | 2.63 (1.97-3.07) | 2.21 (1.58-2.67) | 1.49 (1.37-1.66) | 30/36 / 29/36 / 30/36 / 32/36 |
| Helios G4 PFIB CXe | InLens | fast | 12 | 6.59 (5.49-8.13) | 7.36 (4.00-9.38) | 6.09 (5.18-7.61) | 5.53 (4.86-5.95) | 23/36 / 24/36 / 24/36 / 27/36 |
| Helios G4 PFIB CXe | InLens | slow | 12 | 2.67 (2.26-2.89) | 3.87 (2.10-4.97) | 3.16 (2.91-3.52) | 2.00 (1.53-2.70) | 28/36 / 27/36 / 25/36 / 30/36 |
| Zeiss Gemini | BSE | fast | 12 | 9.70 (5.40-12.71) | 2.58 (2.33-2.80) | 8.12 (6.28-10.76) | 3.07 (2.82-3.51) | 19/36 / 32/36 / 25/36 / 31/36 |
| Zeiss Gemini | BSE | slow | 12 | 2.11 (1.78-2.36) | 1.73 (1.55-1.90) | 2.06 (1.76-2.50) | 1.55 (1.33-1.69) | 31/36 / 32/36 / 32/36 / 34/36 |
| Zeiss Gemini | SE | fast | 12 | 3.08 (2.61-3.44) | 1.76 (1.51-1.90) | 3.51 (2.58-4.29) | 1.59 (1.49-1.80) | 29/36 / 36/36 / 26/36 / 36/36 |
| Zeiss Gemini | SE | slow | 11 | 1.46 (1.06-2.16) | 1.01 (0.55-1.58) | 1.18 (0.99-1.51) | 0.80 (0.54-1.04) | 30/33 / 32/33 / 32/33 / 33/33 |
| Zeiss Gemini | InLens | fast | 12 | 11.80 (10.45-13.15) | 12.01 (10.29-14.10) | 11.90 (10.45-12.76) | 10.15 (8.19-11.46) | 19/36 / 17/36 / 21/36 / 19/36 |
| Zeiss Gemini | InLens | slow | 12 | 5.32 (4.39-7.04) | 5.21 (2.82-7.09) | 5.21 (4.90-5.47) | 3.78 (2.91-5.14) | 22/36 / 23/36 / 24/36 / 25/36 |
| VEGA3 XMH | BSE | fast | 11 | 13.59 (12.43-15.16) | 7.63 (5.58-11.36) | 16.51 (14.66-19.21) | 7.68 (3.64-9.71) | 20/33 / 25/33 / 21/33 / 22/33 |
| VEGA3 XMH | BSE | slow | 12 | 8.70 (7.86-10.01) | 7.72 (7.02-8.96) | 9.22 (7.63-12.23) | 9.09 (7.19-10.77) | 22/36 / 22/36 / 20/36 / 19/36 |
| VEGA3 XMH | SE | fast | 12 | 18.98 (18.38-19.70) | 6.12 (3.92-8.31) | 17.58 (15.46-19.01) | 6.75 (5.01-8.56) | 15/36 / 23/36 / 20/36 / 23/36 |
| VEGA3 XMH | SE | slow | 12 | 8.57 (7.43-9.67) | 9.02 (7.34-10.14) | 8.45 (7.24-10.19) | 7.97 (6.26-9.68) | 19/36 / 18/36 / 19/36 / 21/36 |

| Group | Images | MAE (pp), starter-only | MAE (pp), E15 | MAE (pp), E16 | MAE (pp), E17 | Within 5 pp |
|---|---|---|---|---|---|---|
| fast BSE, all instruments | 35 | 7.72 (5.90-8.70) | 3.69 (3.03-4.87) | 8.01 (7.31-8.42) | 3.88 (2.70-4.61) | 75/105 / 92/105 / 80/105 / 86/105 |
| fast BSE, Helios G4 PFIB CXe | 12 | 1.55 (1.36-1.70) | 1.75 (1.56-1.95) | 1.65 (1.22-1.96) | 1.80 (1.74-1.84) | 36/36 / 35/36 / 34/36 / 33/36 |
| fast BSE, Zeiss Gemini | 12 | 9.70 (5.40-12.71) | 2.58 (2.33-2.80) | 8.12 (6.28-10.76) | 3.07 (2.82-3.51) | 19/36 / 32/36 / 25/36 / 31/36 |
| fast BSE, VEGA3 XMH | 11 | 13.59 (12.43-15.16) | 7.63 (5.58-11.36) | 16.51 (14.66-19.21) | 7.68 (3.64-9.71) | 20/33 / 25/33 / 21/33 / 22/33 |
| all 189 | 189 | 6.19 (5.85-6.62) | 4.69 (3.63-5.74) | 6.22 (5.65-6.78) | 4.15 (3.45-4.57) | 406/567 / 438/567 / 411/567 / 446/567 |

E12 two-step rule on the 35 fast BSE images (plain mean over images, as E12). Each cell: **starter-only / E15 / E16 / E17**.

All 35:

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 2 / 2 / 3 | 0.54 / 0.86 / 0.60 / 0.77 | 5.12 / 3.47 / 5.36 / 3.67 | 1.87 / 2.35 / 5.47 / 2.35 | 8.67 / 4.88 / 8.23 / 6.24 | 20 / 10 / 19 / 14 | 5 / 8 / 2 / 7 |
| 1.5 | 0 / 2 / 2 / 3 | 0.60 / 0.86 / 0.66 / 0.89 | 5.12 / 3.53 / 5.31 / 3.85 | 2.01 / 2.43 / 5.14 / 2.64 | 7.89 / 3.23 / 7.55 / 4.01 | 18 / 6 / 17 / 8 | 7 / 8 / 2 / 10 |
| 2.0 | 0 / 2 / 2 / 3 | 0.69 / 0.86 / 0.71 / 0.91 | 5.14 / 3.54 / 5.30 / 3.83 | 2.09 / 2.44 / 4.96 / 2.58 | 7.55 / 2.79 / 7.21 / 3.67 | 17 / 5 / 16 / 7 | 9 / 9 / 3 / 10 |
| **2.5** | 0 / 2 / 2 / 3 | 0.77 / 0.91 / 0.74 / 0.94 | 5.13 / 3.55 / 5.29 / 3.70 | 2.03 / 2.48 / 4.87 / 2.60 | 7.21 / 2.45 / 6.88 / 2.89 | 16 / 4 / 15 / 5 | 9 / 10 / 3 / 11 |
| 3.0 | 0 / 2 / 2 / 3 | 0.77 / 0.91 / 0.74 / 0.94 | 5.19 / 3.55 / 5.38 / 3.67 | 2.10 / 2.48 / 4.98 / 2.57 | 6.88 / 2.45 / 6.44 / 2.45 | 15 / 4 / 14 / 4 | 9 / 10 / 4 / 11 |
| 3.5 | 2 / 2 / 2 / 4 | 0.83 / 0.94 / 0.77 / 0.97 | 5.18 / 3.54 / 5.38 / 3.67 | 2.39 / 2.51 / 4.81 / 2.85 | 6.54 / 2.02 / 6.44 / 2.45 | 14 / 3 / 14 / 4 | 9 / 11 / 4 / 11 |
| 4.0 | 3 / 2 / 1 / 4 | 0.83 / 0.94 / 0.80 / 0.97 | 5.24 / 3.54 / 5.24 / 3.67 | 2.46 / 2.51 / 4.60 / 2.85 | 5.86 / 2.02 / 5.56 / 2.12 | 12 / 3 / 12 / 3 | 9 / 11 / 5 / 11 |

Helios G4 PFIB CXe (12 images):

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 0 / 0 / 1 | 0.75 / 0.92 / 0.83 / 1.00 | 1.40 / 1.78 / 1.49 / 1.80 | 1.46 / 1.57 / 1.34 / 1.80 | 6.00 / 2.67 / 6.00 / 1.00 | 3 / 1 / 3 / 0 | 1 / 2 / 0 / 2 |
| 1.5 | 0 / 0 / 0 / 1 | 0.75 / 0.92 / 0.83 / 1.00 | 1.40 / 1.78 / 1.47 / 1.80 | 1.46 / 1.57 / 1.32 / 1.80 | 6.00 / 2.67 / 4.33 / 1.00 | 3 / 1 / 2 / 0 | 1 / 2 / 0 / 2 |
| 2.0 | 0 / 0 / 0 / 1 | 0.83 / 0.92 / 0.83 / 1.00 | 1.40 / 1.78 / 1.47 / 1.80 | 1.37 / 1.57 / 1.32 / 1.80 | 6.00 / 2.67 / 4.33 / 1.00 | 3 / 1 / 2 / 0 | 1 / 2 / 0 / 2 |
| **2.5** | 0 / 0 / 0 / 1 | 1.00 / 0.92 / 0.83 / 1.00 | 1.37 / 1.78 / 1.47 / 1.80 | 1.37 / 1.57 / 1.32 / 1.80 | 4.33 / 2.67 / 4.33 / 1.00 | 2 / 1 / 2 / 0 | 1 / 2 / 0 / 2 |
| 3.0 | 0 / 0 / 0 / 1 | 1.00 / 0.92 / 0.83 / 1.00 | 1.53 / 1.78 / 1.47 / 1.80 | 1.53 / 1.57 / 1.32 / 1.80 | 2.67 / 2.67 / 4.33 / 1.00 | 1 / 1 / 2 / 0 | 1 / 2 / 0 / 2 |
| 3.5 | 0 / 0 / 0 / 1 | 1.00 / 1.00 / 0.92 / 1.00 | 1.50 / 1.78 / 1.47 / 1.80 | 1.50 / 1.78 / 1.24 / 1.80 | 1.00 / 2.67 / 4.33 / 1.00 | 0 / 1 / 2 / 0 | 1 / 3 / 0 / 2 |
| 4.0 | 0 / 0 / 0 / 1 | 1.00 / 1.00 / 0.92 / 1.00 | 1.50 / 1.78 / 1.47 / 1.80 | 1.50 / 1.78 / 1.24 / 1.80 | 1.00 / 2.67 / 4.33 / 1.00 | 0 / 1 / 2 / 0 | 1 / 3 / 0 / 2 |

Zeiss Gemini (12 images):

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 1 / 1 / 1 | 0.42 / 0.92 / 0.67 / 0.83 | 3.95 / 2.44 / 3.56 / 2.67 | 2.05 / 2.25 / 2.40 / 2.53 | 6.82 / 4.23 / 6.17 / 4.23 | 9 / 5 / 8 / 5 | 2 / 2 / 2 / 3 |
| 1.5 | 0 / 1 / 1 / 1 | 0.58 / 0.92 / 0.67 / 1.00 | 3.92 / 2.59 / 3.56 / 2.92 | 2.37 / 2.42 / 2.40 / 2.92 | 6.17 / 2.29 / 6.17 / 2.94 | 8 / 2 / 8 / 3 | 4 / 2 / 2 / 4 |
| 2.0 | 0 / 1 / 1 / 1 | 0.58 / 0.92 / 0.67 / 1.00 | 3.92 / 2.62 / 3.56 / 2.92 | 2.37 / 2.44 / 2.40 / 2.92 | 6.17 / 1.65 / 6.17 / 2.94 | 8 / 1 / 8 / 3 | 4 / 3 / 2 / 4 |
| **2.5** | 0 / 1 / 1 / 1 | 0.58 / 1.00 / 0.67 / 1.00 | 3.92 / 2.62 / 3.56 / 2.86 | 2.37 / 2.62 / 2.40 / 2.86 | 6.17 / 1.65 / 6.17 / 2.29 | 8 / 1 / 8 / 2 | 4 / 4 / 2 / 4 |
| 3.0 | 0 / 1 / 1 / 1 | 0.58 / 1.00 / 0.67 / 1.00 | 3.92 / 2.62 / 3.81 / 2.79 | 2.37 / 2.62 / 2.78 / 2.79 | 6.17 / 1.65 / 5.53 / 1.65 | 8 / 1 / 7 / 1 | 4 / 4 / 3 / 4 |
| 3.5 | 2 / 1 / 1 / 1 | 0.75 / 1.00 / 0.67 / 1.00 | 3.92 / 2.57 / 3.81 / 2.79 | 3.28 / 2.57 / 2.78 / 2.79 | 6.17 / 1.00 / 5.53 / 1.65 | 8 / 0 / 7 / 1 | 4 / 4 / 3 / 4 |
| 4.0 | 2 / 1 / 0 / 1 | 0.75 / 1.00 / 0.75 / 1.00 | 3.92 / 2.57 / 3.41 / 2.79 | 3.28 / 2.57 / 2.34 / 2.79 | 6.17 / 1.00 / 4.23 / 1.65 | 8 / 0 / 5 / 1 | 4 / 4 / 4 / 4 |

VEGA3 XMH (11 images):

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|
| 1.0 | 0 / 1 / 1 / 1 | 0.45 / 0.73 / 0.27 / 0.45 | 10.46 / 6.44 / 11.56 / 6.80 | 2.43 / 3.56 / 27.39 / 3.31 | 23.73 / 12.36 / 23.73 / 26.57 | 8 / 4 / 8 / 9 | 2 / 4 / 0 / 2 |
| 1.5 | 0 / 1 / 1 / 1 | 0.45 / 0.73 / 0.45 / 0.64 | 10.49 / 6.47 / 11.41 / 7.10 | 2.49 / 3.61 / 17.14 / 3.63 | 20.89 / 9.52 / 20.89 / 15.20 | 7 / 3 / 7 / 5 | 2 / 4 / 0 / 4 |
| 2.0 | 0 / 1 / 1 / 1 | 0.64 / 0.73 / 0.64 / 0.73 | 10.57 / 6.47 / 11.36 / 7.06 | 2.82 / 3.61 / 13.09 / 3.26 | 18.05 / 9.52 / 18.05 / 12.36 | 6 / 3 / 6 / 4 | 4 / 4 / 1 / 4 |
| **2.5** | 0 / 1 / 1 / 1 | 0.73 / 0.82 / 0.73 / 0.82 | 10.57 / 6.51 / 11.36 / 6.69 | 2.73 / 3.41 / 11.76 / 3.32 | 18.05 / 6.68 / 15.20 / 9.52 | 6 / 2 / 5 / 3 | 4 / 4 / 1 / 5 |
| 3.0 | 0 / 1 / 1 / 1 | 0.73 / 0.82 / 0.73 / 0.82 | 10.57 / 6.51 / 11.36 / 6.69 | 2.73 / 3.41 / 11.76 / 3.32 | 18.05 / 6.68 / 15.20 / 9.52 | 6 / 2 / 5 / 3 | 4 / 4 / 1 / 5 |
| 3.5 | 0 / 1 / 1 / 2 | 0.73 / 0.82 / 0.73 / 0.91 | 10.57 / 6.51 / 11.36 / 6.69 | 2.73 / 3.41 / 11.76 / 4.20 | 18.05 / 6.68 / 15.20 / 9.52 | 6 / 2 / 5 / 3 | 4 / 4 / 1 / 5 |
| 4.0 | 1 / 1 / 1 / 2 | 0.73 / 0.82 / 0.73 / 0.91 | 10.75 / 6.51 / 11.36 / 6.68 | 2.98 / 3.41 / 11.76 / 4.19 | 12.36 / 6.68 / 15.20 / 6.68 | 4 / 2 / 5 / 2 | 4 / 4 / 1 / 5 |

Wrong accepts on the 35 fast BSE images, by name, at τ = 2.5 pp:
- starter-only: none
- E15: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast)
- E16: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow)
- E17: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast)

E17 wrong accepts on the fast BSE images, every τ:
- τ = 1.0: files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast); files 558+557 VEGA3 XMH AsCast_Detail_Nital -6.49 pp (after slow)
- τ = 1.5: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast)
- τ = 2.0: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast)
- τ = 2.5: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast)
- τ = 3.0: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast)
- τ = 3.5: files 142+141 VEGA3 XMH AsCast_Detail_Vilella +12.10 pp (after slow); files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast)
- τ = 4.0: files 142+141 VEGA3 XMH AsCast_Detail_Vilella +12.10 pp (after slow); files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast)

Largest accepted error at τ = 2.5 pp (starter-only / E15 / E16 / E17): 4.94 / 7.90 / 80.63 / 6.67 pp.

## 4. File 190 (VEGA3, fast BSE), by name

E16 accepted this image at the fast scan 80.6 pp off; the starter-only rule refused it. Fractions of the three trainings of the fold, the E12 decision at each τ, and the final error.

| Model set | Field | Fast fractions, seeds 0 / 1 / 2 (%) | Fast range (pp) | Label (%) | Decision at τ = 2.5 pp | Final signed error (pp) | Accepted at τ (pp) |
|---|---|---|---|---|---|---|---|
| starter-only | Q980_9h_AC_Detail_Vilella (190+189) | 95.5 / 99.9 / 99.9 | 4.42 | 19.3 | abstain | +64.47 | none |
| E15 | Q980_9h_AC_Detail_Vilella (190+189) | 43.7 / 89.1 / 42.4 | 46.77 | 19.3 | abstain | +29.96 | none |
| E16 | Q980_9h_AC_Detail_Vilella (190+189) | 99.9 / 99.9 / 100.0 | 0.10 | 19.3 | accept_fast | +80.63 | 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 |
| E17 | Q980_9h_AC_Detail_Vilella (190+189) | 26.3 / 82.0 / 74.5 | 55.66 | 19.3 | abstain | +31.59 | none |

## 5. Diagnosis on the two Q980_9h_AC Overviews

As E16 (pilot `shell.py`): the labelled carbide is split into light and dark by a two-component Gaussian mixture on the smoothed slow BSE image; interior = label eroded by a 9 x 9 ellipse. Missed = share of that interior the fast BSE maps (three seeds averaged) do not call carbide. Errors: three-seed mean signed (pp). Each cell: **starter-only / E15 / E16 / E17** (E15 maps were not kept: n/a).

| Overview | Light interior missed, fast (%) | Dark interior missed, fast (%) | Light interior missed, slow (%) | Fast BSE error (pp) | Slow BSE error (pp) |
|---|---|---|---|---|---|
| Q980_9h_AC_Overview_Nital | 81.3 / n/a / 77.8 / 76.0 | 4.1 / n/a / 3.8 / 2.9 | 65.8 / n/a / 21.9 / 20.8 | -4.69 / n/a / -4.18 / -3.79 | -3.22 / n/a / -0.38 / -0.50 |
| Q980_9h_AC_Overview_Vilella | 37.7 / n/a / 11.6 / 11.2 | 0.6 / n/a / 0.3 / 0.2 | 7.2 / n/a / 3.6 / 3.5 | -4.00 / n/a / -1.47 / -1.40 | -1.43 / n/a / -0.92 / -0.91 |

## 6. Harm check on AsCast and Q980_0h_WC (no shell seen)

Signed error, mean over seeds 0-2 (pp); positive = more carbide called than labelled, which painted shells could cause near carbides. Each cell: **starter-only / E15 / E16 / E17**.

| Field | Fast BSE | Slow BSE |
|---|---|---|
| AsCast_Detail_Nital | +6.26 / +2.13 / +0.49 / +4.21 | -1.21 / -0.14 / -2.45 / -3.08 |
| AsCast_Detail_Vilella | -4.04 / -4.23 / -4.47 / -4.70 | +1.20 / -4.10 / +2.59 / -3.69 |
| AsCast_Overview_Nital | +1.97 / -1.98 / +2.55 / +3.33 | -1.77 / -2.53 / -3.59 / -3.55 |
| AsCast_Overview_Vilella | +2.66 / +1.88 / +0.53 / +0.93 | +0.85 / +0.06 / +0.17 / -0.40 |
| Q980_0h_WC_Detail_Nital | +1.03 / +1.02 / +0.97 / +1.26 | +0.97 / +1.21 / +0.90 / +1.12 |
| Q980_0h_WC_Detail_Vilella | +0.30 / +0.45 / +0.21 / +0.33 | +0.04 / +0.16 / -0.07 / +0.04 |
| Q980_0h_WC_Overview_Nital | +1.95 / +1.72 / +2.48 / +2.69 | +1.81 / +1.13 / +1.99 / +1.23 |
| Q980_0h_WC_Overview_Vilella | +1.52 / +1.08 / +1.87 / +1.44 | +1.03 / +0.44 / +1.28 / +0.55 |
| **AsCast, 4 fields** | +1.71 / -0.55 / -0.23 / +0.94 | -0.23 / -1.68 / -0.82 / -2.68 |
| **Q980_0h_WC, 4 fields** | +1.20 / +1.07 / +1.38 / +1.43 | +0.96 / +0.73 / +1.03 / +0.73 |

---
Written 2026-12-16T04:54:52-05:00 by `scripts/e17_summary.py`.
