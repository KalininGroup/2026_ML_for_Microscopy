# P2: held-out U-Nets on three other microscopes (Helios G4 PFIB CXe, Zeiss Gemini, VEGA3 XMH)

Evaluated 2026-12-14T20:14:19-0500 by scripts/other_sem_eval.py. No training, no tuning; masks only score. Each image is predicted only by the three outer models (seeds 0-2) of its own specimen's fold, i.e. models trained on the other two specimens' Helios NanoLab 10 kV BSE/SE images. Prediction = p > 0.5 of the mean sigmoid map over 8 test-time transforms, per-image z-score, central 1024 x 1024 crop of the registered frame (no resizing, see mask_check.md). Per-image rows: roi_results.csv.

Images: 189 (567 image-seed records). 10 kV only. Missing from the archive: 20.

## Error by microscope, detector and dwell

MAE = mean |predicted - reference| fraction in pp, averaged over regions within a specimen, then over specimens (as E1), per seed; shown as mean over seeds 0-2 (min-max). Within 5 pp: images with error <= 5 pp, all three seeds pooled. Mean signed error: same weighting, mean over seeds. NanoLab: results/e1_seeds012, same detector and dwell class (BSE vs bse_low/bse_high, SE vs se_low/se_high). NanoLab dwell: low 0.3 or 0.5 us, high 10 us.

| SEM | Detector | Dwell class (us) | Regions | MAE pp | Within 5 pp | Mean signed pp | NanoLab view | NanoLab MAE pp | NanoLab within 5 pp |
|---|---|---|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | BSE | low 0.5 | 12 | 1.55 (1.36-1.70) | 36/36 | -0.23 | bse_low | 3.09 (2.43-3.60) | 31/36 |
| Helios G4 PFIB CXe | BSE | high 10.0 | 12 | 1.13 (1.01-1.21) | 36/36 | +0.06 | bse_high | 1.18 (0.98-1.29) | 36/36 |
| Helios G4 PFIB CXe | SE | low 0.5 | 11 | 2.93 (2.75-3.17) | 27/33 | +2.70 | se_low | 5.31 (3.25-6.49) | 24/36 |
| Helios G4 PFIB CXe | SE | high 10.0 | 12 | 2.30 (1.87-2.66) | 30/36 | +1.93 | se_high | 2.19 (1.97-2.43) | 31/36 |
| Helios G4 PFIB CXe | InLens | low 0.5 | 12 | 6.59 (5.49-8.13) | 23/36 | +4.95 | none (no NanoLab InLens in E1) | n/a | n/a |
| Helios G4 PFIB CXe | InLens | high 10.0 | 12 | 2.67 (2.26-2.89) | 28/36 | +2.30 | none (no NanoLab InLens in E1) | n/a | n/a |
| Zeiss Gemini | BSE | low 1.667 | 12 | 9.70 (5.40-12.71) | 19/36 | +5.89 | bse_low | 3.09 (2.43-3.60) | 31/36 |
| Zeiss Gemini | BSE | high 12.933 | 12 | 2.11 (1.78-2.36) | 31/36 | +0.09 | bse_high | 1.18 (0.98-1.29) | 36/36 |
| Zeiss Gemini | SE | low 1.667 | 12 | 3.08 (2.61-3.44) | 29/36 | +1.59 | se_low | 5.31 (3.25-6.49) | 24/36 |
| Zeiss Gemini | SE | high 12.933 | 11 | 1.46 (1.06-2.16) | 30/33 | +1.18 | se_high | 2.19 (1.97-2.43) | 31/36 |
| Zeiss Gemini | InLens | low 1.667 | 12 | 11.80 (10.45-13.15) | 19/36 | +10.99 | none (no NanoLab InLens in E1) | n/a | n/a |
| Zeiss Gemini | InLens | high 12.933 | 12 | 5.32 (4.39-7.04) | 22/36 | +3.72 | none (no NanoLab InLens in E1) | n/a | n/a |
| VEGA3 XMH | BSE | low 0.32 | 11 | 13.59 (12.43-15.16) | 20/33 | +11.20 | bse_low | 3.09 (2.43-3.60) | 31/36 |
| VEGA3 XMH | BSE | high 10.0 | 12 | 8.70 (7.86-10.01) | 22/36 | +5.57 | bse_high | 1.18 (0.98-1.29) | 36/36 |
| VEGA3 XMH | SE | low 0.32 | 12 | 18.98 (18.38-19.70) | 15/36 | +16.61 | se_low | 5.31 (3.25-6.49) | 24/36 |
| VEGA3 XMH | SE | high 10.0 | 12 | 8.57 (7.43-9.67) | 19/36 | +6.60 | se_high | 2.19 (1.97-2.43) | 31/36 |

Both dwells together (each region contributes its low and high image):

| SEM | Detector | Images | MAE pp | Within 5 pp | NanoLab same detector, both dwells: MAE pp | Within 5 pp |
|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | BSE | 24 | 1.34 (1.27-1.46) | 72/72 | 2.13 (1.70-2.43) | 67/72 |
| Helios G4 PFIB CXe | SE | 23 | 2.58 (2.27-2.76) | 57/69 | 3.75 (2.61-4.46) | 55/72 |
| Helios G4 PFIB CXe | InLens | 24 | 4.63 (4.19-5.51) | 51/72 | n/a | n/a |
| Zeiss Gemini | BSE | 24 | 5.91 (3.59-7.53) | 50/72 | 2.13 (1.70-2.43) | 67/72 |
| Zeiss Gemini | SE | 23 | 2.33 (1.85-2.86) | 59/69 | 3.75 (2.61-4.46) | 55/72 |
| Zeiss Gemini | InLens | 24 | 8.56 (7.48-10.09) | 41/72 | n/a | n/a |
| VEGA3 XMH | BSE | 23 | 10.63 (9.79-11.16) | 42/69 | 2.13 (1.70-2.43) | 67/72 |
| VEGA3 XMH | SE | 24 | 13.77 (13.15-14.68) | 34/72 | 3.75 (2.61-4.46) | 55/72 |

All other-microscope images together: MAE 6.19 (5.85-6.62) pp, within 5 pp 406/567.

Largest errors (mean over seeds):

| File | SEM | Detector | Dwell | Region | Error pp | Signed pp | IoU |
|---|---|---|---|---|---|---|---|
| 190 | VEGA3 XMH | BSE | low | Q980_9h_AC_Detail_Vilella | 79.12 | +79.12 | 0.196 |
| 188 | VEGA3 XMH | SE | low | Q980_9h_AC_Detail_Vilella | 76.07 | +76.07 | 0.190 |
| 416 | Zeiss Gemini | InLens | low | Q980_9h_AC_Overview_Vilella | 54.88 | +54.88 | 0.248 |
| 600 | VEGA3 XMH | SE | low | Q980_9h_AC_Overview_Nital | 51.17 | +51.17 | 0.245 |
| 604 | VEGA3 XMH | SE | low | Q980_9h_AC_Detail_Nital | 46.62 | +46.62 | 0.370 |
| 141 | VEGA3 XMH | BSE | high | AsCast_Detail_Vilella | 41.30 | +41.30 | 0.523 |
| 18 | Helios G4 PFIB CXe | InLens | low | AsCast_Overview_Vilella | 35.48 | +35.48 | 0.407 |
| 342 | Zeiss Gemini | BSE | low | AsCast_Overview_Vilella | 34.90 | +34.90 | 0.448 |
| 189 | VEGA3 XMH | BSE | high | Q980_9h_AC_Detail_Vilella | 27.65 | +27.65 | 0.413 |
| 139 | VEGA3 XMH | SE | high | AsCast_Detail_Vilella | 26.15 | +26.15 | 0.597 |

Mean error per region (all microscopes, detectors, dwells, seeds): Q980_9h_AC_Detail_Vilella 13.6; AsCast_Overview_Vilella 11.4; AsCast_Detail_Vilella 10.1; Q980_9h_AC_Overview_Vilella 7.1; AsCast_Overview_Nital 6.9; Q980_9h_AC_Overview_Nital 5.2; AsCast_Detail_Nital 5.0; Q980_0h_WC_Overview_Vilella 4.3; Q980_9h_AC_Detail_Nital 4.3; Q980_0h_WC_Detail_Nital 3.9; Q980_0h_WC_Detail_Vilella 1.7; Q980_0h_WC_Overview_Nital 0.8 pp.

## Do the label-free features flag the bad images?

Bad = error > 5 pp. Records = image x seed (each seed's own map and features). Top third = the third of records with the largest feature value (pooled over all microscopes, detectors and seeds; by chance about one third of the bad records would fall there). Spearman = rank correlation of the feature with error_pp. No p-values: records share regions (12), specimens (3) and models, so they are far from independent.

Bad records: 161/567 (images bad in all three seeds: 36/189).

| Feature | Bad records in top third | Top-third records that are bad | Spearman with error (pooled) | Spearman per seed (0, 1, 2) |
|---|---|---|---|---|
| TTA spread (std of the 8 member fractions, pp) | 125/161 | 125/189 | +0.73 | +0.73, +0.73, +0.71 |
| uncertain share (0.3 < p < 0.7) | 130/161 | 130/189 | +0.78 | +0.78, +0.77, +0.77 |
| threshold sensitivity f(p>0.4) - f(p>0.6), pp | 129/161 | 129/189 | +0.77 | +0.78, +0.76, +0.77 |

Within each microscope (seeds pooled): bad records in that microscope's own top third, and Spearman:

| SEM | Bad records | TTA spread | uncertain share | threshold sensitivity f(p>0.4) - f(p>0.6), pp |
|---|---|---|---|---|
| Helios G4 PFIB CXe | 33/213 | 32/33 in top third, rho +0.65 | 31/33 in top third, rho +0.75 | 31/33 in top third, rho +0.74 |
| Zeiss Gemini | 63/213 | 49/63 in top third, rho +0.74 | 54/63 in top third, rho +0.81 | 53/63 in top third, rho +0.82 |
| VEGA3 XMH | 65/141 | 34/65 in top third, rho +0.59 | 36/65 in top third, rho +0.59 | 37/65 in top third, rho +0.59 |

Spearman of each feature with the signed error (pooled): TTA spread +0.40; uncertain share +0.42; threshold sensitivity f(p>0.4) - f(p>0.6), pp +0.41.

## Limitations

- Only 10 kV images were used. The NanoLab training images were also 10 kV, so voltage is held fixed; 5 and 20 kV were not tested.
- Dwell differs from NanoLab: Helios G4 PFIB CXe: low 0.5 us, high 10.0 us; Zeiss Gemini: low 1.667 us, high 12.933 us; VEGA3 XMH: low 0.32 us, high 10.0 us (NanoLab low 0.3/0.5 us, high 10 us). Beam current, working distance, gun (VEGA3 has a tungsten gun) and detector hardware also differ, so a difference from NanoLab cannot be attributed to any one setting.
- InLens has no NanoLab comparison in E1 (the models were trained on BSE and SE only).
- No resizing was done: the archive frames are already registered to the NanoLab frame (identical frame shapes and masks, mask_check.md). The metadata pixel sizes describe native acquisitions (other microscopes 13-17 nm Detail, 67-74 nm Overview vs NanoLab 19.2 / 104.2 nm), so the registered images were resampled by the dataset authors (method unknown). If the registered frame keeps the NanoLab pixel size (its calibration is not given), the other microscopes' images were downsampled about 1.4-1.55x (Overview) and 1.15-1.45x (Detail), which changes texture, sharpness and noise compared with a native acquisition at NanoLab pixel size.
- The masks are shared: every other-microscope image is scored against the single annotation of its region (WEKA plus expert correction; the microscope it was drawn on is not stated). Errors include residual misregistration between the other microscope's image and that label (offsets in mask_check.md) and the NanoLab view-to-label offsets already noted in E1.
- 12 regions from 3 specimens; the same regions appear on every microscope, so images are not independent samples, and the three seeds share data. Counts and rank correlations are descriptive; no p-values are given.
- The top-third rule is defined on this same set of records (pooled), so it describes ranking, not a deployable threshold; a threshold fitted on NanoLab data was not tested here.
- The NanoLab comparison uses E1's crops and the same 1024 window; the other-microscope crops cover the same registered area (same crop_yxhw). Some other-microscope images clip to black (zero-valued pixels up to 6.37% of a crop), which NanoLab crops rarely do.
