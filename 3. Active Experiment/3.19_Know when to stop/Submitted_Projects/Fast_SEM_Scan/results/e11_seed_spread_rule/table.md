# E11: fixed seed-spread threshold (post hoc exploration)

Rule: the estimate is the mean of the fractions from three trainings (seeds 0, 1, 2); accept if their standard deviation is at most 1.0 pp. Nothing is fitted. Choices fixed before the computation: `logs/e11_choices_before_run.md`. The other-microscope images show the same 12 fields with the same labels on three other SEMs (extension P2), so this tests a new instrument, not a new specimen.

## Other-microscope images (the test)

| Group | Images | Outside 5 pp | Accepted, within | Accepted, outside (wrong accept) | Not accepted, within | Not accepted, outside | Share accepted | Mean error, all (pp) | Mean error, accepted (pp) |
|---|---|---|---|---|---|---|---|---|---|
| all images | 189 | 55 | 112 | 9 | 22 | 46 | 0.64 | 5.98 | 1.80 |
| fast BSE, all instruments | 35 | 10 | 19 | 0 | 6 | 10 | 0.54 | 7.37 | 1.91 |
| Helios G4 PFIB CXe, BSE, slow | 12 | 0 | 12 | 0 | 0 | 0 | 1.00 | 1.13 | 1.13 |
| Helios G4 PFIB CXe, BSE, fast | 12 | 0 | 10 | 0 | 2 | 0 | 0.83 | 1.50 | 1.34 |
| Helios G4 PFIB CXe, InLens, slow | 12 | 3 | 8 | 2 | 1 | 1 | 0.83 | 2.66 | 2.03 |
| Helios G4 PFIB CXe, InLens, fast | 12 | 3 | 7 | 1 | 2 | 2 | 0.67 | 5.87 | 2.65 |
| Helios G4 PFIB CXe, SE, slow | 12 | 3 | 8 | 1 | 1 | 2 | 0.75 | 2.28 | 1.80 |
| Helios G4 PFIB CXe, SE, fast | 11 | 2 | 8 | 1 | 1 | 1 | 0.82 | 2.55 | 1.89 |
| VEGA3 XMH, BSE, slow | 12 | 4 | 6 | 0 | 2 | 4 | 0.50 | 8.57 | 3.00 |
| VEGA3 XMH, BSE, fast | 11 | 5 | 5 | 0 | 1 | 5 | 0.45 | 12.00 | 2.14 |
| VEGA3 XMH, SE, slow | 12 | 6 | 5 | 1 | 1 | 5 | 0.50 | 8.40 | 1.96 |
| VEGA3 XMH, SE, fast | 12 | 7 | 4 | 2 | 1 | 5 | 0.50 | 18.98 | 4.69 |
| Zeiss Gemini, BSE, slow | 12 | 2 | 9 | 1 | 1 | 1 | 0.83 | 2.06 | 1.72 |
| Zeiss Gemini, BSE, fast | 12 | 5 | 4 | 0 | 3 | 5 | 0.33 | 9.00 | 3.06 |
| Zeiss Gemini, InLens, slow | 12 | 5 | 5 | 0 | 2 | 5 | 0.42 | 4.51 | 0.59 |
| Zeiss Gemini, InLens, fast | 12 | 6 | 4 | 0 | 2 | 6 | 0.33 | 11.80 | 1.35 |
| Zeiss Gemini, SE, slow | 11 | 1 | 9 | 0 | 1 | 1 | 0.82 | 1.27 | 0.55 |
| Zeiss Gemini, SE, fast | 12 | 3 | 8 | 0 | 1 | 3 | 0.67 | 2.95 | 0.62 |

Wrong accepts: 9. The ten largest:
- file 140, VEGA3 XMH, SE, fast, AsCast_Detail_Vilella: +15.22 pp, seed spread 0.43 pp
- file 24, Helios G4 PFIB CXe, InLens, fast, AsCast_Detail_Vilella: +12.28 pp, seed spread 0.51 pp
- file 19, Helios G4 PFIB CXe, SE, slow, AsCast_Detail_Vilella: +11.29 pp, seed spread 0.51 pp
- file 23, Helios G4 PFIB CXe, InLens, slow, AsCast_Detail_Vilella: +9.71 pp, seed spread 0.37 pp
- file 14, Helios G4 PFIB CXe, SE, fast, AsCast_Overview_Vilella: +8.48 pp, seed spread 0.62 pp
- file 17, Helios G4 PFIB CXe, InLens, slow, AsCast_Overview_Vilella: +5.99 pp, seed spread 0.79 pp
- file 413, Zeiss Gemini, BSE, slow, Q980_9h_AC_Overview_Vilella: -5.88 pp, seed spread 0.16 pp
- file 551, VEGA3 XMH, SE, slow, AsCast_Overview_Nital: -5.40 pp, seed spread 0.55 pp
- file 552, VEGA3 XMH, SE, fast, AsCast_Overview_Nital: -5.15 pp, seed spread 0.43 pp

## Main data, three-seed ensemble (description only: the threshold was chosen after these were seen)

| Group | Images | Outside 5 pp | Accepted, within | Accepted, outside (wrong accept) | Not accepted, within | Not accepted, outside | Share accepted | Mean error, all (pp) | Mean error, accepted (pp) |
|---|---|---|---|---|---|---|---|---|---|
| bse_low | 12 | 2 | 9 | 0 | 1 | 2 | 0.75 | 2.94 | 2.36 |
| bse_low+bse_high | 12 | 0 | 8 | 0 | 4 | 0 | 0.67 | 1.44 | 1.61 |

Here the estimate is the fraction of the averaged probability map (E8), not the mean of fractions.

---
Inputs (sha256): results\other_sem\roi_results.csv d3ee9edcf596dc05b457b2bb5367141bc85b9521f6e723cba9d96ccf09d95144; results\e8_ensemble\e3\heldout.csv ea77b3540dfda3a563c265df089e4adb620ff3e1420d64b8a5eecfd67234ce29.
Written 2026-12-15T02:48:12-05:00 by scripts/e11_seed_spread_rule.py.
