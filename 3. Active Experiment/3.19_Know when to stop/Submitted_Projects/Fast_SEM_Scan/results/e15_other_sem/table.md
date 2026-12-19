# E15 (post hoc): other-microscope images, trained with extra images

Each image predicted only by the three outer models (seeds 0-2) of the fold that held its specimen out; same crop and inference as `scripts/other_sem_eval.py`. MAE as there: per seed, mean over the regions of a specimen, then over specimens; mean over seeds (min-max). Within 5 pp: image × seed records, seeds pooled. Starter-only: `results/other_sem/roi_results.csv`.

**Seen** = an instrument E15 trained on (PFIB, Zeiss; BSE and SE), but never on this specimen. **Unseen** = VEGA3 (never trained on) and InLens (no InLens image was trained on).

| SEM | Detector | Dwell | E15 has seen | Images | Starter-only MAE (pp) | E15 MAE (pp) | Starter-only within 5 pp | E15 within 5 pp |
|---|---|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | BSE | fast | yes | 12 | 1.55 (1.36-1.70) | 1.75 (1.56-1.95) | 36/36 | 35/36 |
| Helios G4 PFIB CXe | BSE | slow | yes | 12 | 1.13 (1.01-1.21) | 1.29 (1.22-1.38) | 36/36 | 36/36 |
| Helios G4 PFIB CXe | SE | fast | yes | 11 | 2.93 (2.75-3.17) | 4.30 (1.80-5.55) | 27/33 | 27/33 |
| Helios G4 PFIB CXe | SE | slow | yes | 12 | 2.30 (1.87-2.66) | 2.63 (1.97-3.07) | 30/36 | 29/36 |
| Helios G4 PFIB CXe | InLens | fast | no | 12 | 6.59 (5.49-8.13) | 7.36 (4.00-9.38) | 23/36 | 24/36 |
| Helios G4 PFIB CXe | InLens | slow | no | 12 | 2.67 (2.26-2.89) | 3.87 (2.10-4.97) | 28/36 | 27/36 |
| Zeiss Gemini | BSE | fast | yes | 12 | 9.70 (5.40-12.71) | 2.58 (2.33-2.80) | 19/36 | 32/36 |
| Zeiss Gemini | BSE | slow | yes | 12 | 2.11 (1.78-2.36) | 1.73 (1.55-1.90) | 31/36 | 32/36 |
| Zeiss Gemini | SE | fast | yes | 12 | 3.08 (2.61-3.44) | 1.76 (1.51-1.90) | 29/36 | 36/36 |
| Zeiss Gemini | SE | slow | yes | 11 | 1.46 (1.06-2.16) | 1.01 (0.55-1.58) | 30/33 | 32/33 |
| Zeiss Gemini | InLens | fast | no | 12 | 11.80 (10.45-13.15) | 12.01 (10.29-14.10) | 19/36 | 17/36 |
| Zeiss Gemini | InLens | slow | no | 12 | 5.32 (4.39-7.04) | 5.21 (2.82-7.09) | 22/36 | 23/36 |
| VEGA3 XMH | BSE | fast | no | 11 | 13.59 (12.43-15.16) | 7.63 (5.58-11.36) | 20/33 | 25/33 |
| VEGA3 XMH | BSE | slow | no | 12 | 8.70 (7.86-10.01) | 7.72 (7.02-8.96) | 22/36 | 22/36 |
| VEGA3 XMH | SE | fast | no | 12 | 18.98 (18.38-19.70) | 6.12 (3.92-8.31) | 15/36 | 23/36 |
| VEGA3 XMH | SE | slow | no | 12 | 8.57 (7.43-9.67) | 9.02 (7.34-10.14) | 19/36 | 18/36 |

| Group | Images | Starter-only MAE (pp) | E15 MAE (pp) | Starter-only within 5 pp | E15 within 5 pp |
|---|---|---|---|---|---|
| fast BSE, PFIB + Zeiss (seen) | 24 | 5.62 (3.48-7.04) | 2.16 (2.04-2.37) | 55/72 | 67/72 |
| fast BSE, VEGA3 (unseen) | 11 | 13.59 (12.43-15.16) | 7.63 (5.58-11.36) | 20/33 | 25/33 |
| all seen (PFIB + Zeiss, BSE + SE) | 94 | 3.04 (2.36-3.59) | 2.07 (1.64-2.38) | 238/282 | 259/282 |
| all VEGA3 (unseen) | 47 | 12.28 (11.72-13.00) | 7.47 (6.44-9.41) | 76/141 | 88/141 |
| all InLens (unseen detector) | 48 | 6.59 (6.14-7.14) | 7.11 (4.80-8.78) | 92/144 | 91/144 |
| all 189 | 189 | 6.19 (5.85-6.62) | 4.69 (3.63-5.74) | 406/567 | 438/567 |
