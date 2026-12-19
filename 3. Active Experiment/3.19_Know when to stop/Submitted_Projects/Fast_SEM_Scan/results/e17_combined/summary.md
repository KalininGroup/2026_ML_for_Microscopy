# E17 (post hoc): extra images and painted shells together

> Post hoc on all 12 fields and all other-microscope images (E15 and E16 had been seen): a description, not a test. The starter-only models stay the headline. Choices fixed before any E17 number: `logs/e17_choices_before_run.md`.

Checks before any E17 number was read: the E12 driver reproduced all 350 saved starter-only E12 sweep numbers, and the saved E15 (490) and E16 (490) sweep numbers from their saved fractions; the two numbers the reading names come out of the saved rows (E15 fast BSE 2.1321 pp, E16 slow BSE 1.4100 pp). The evaluation code reproduced a starter-only model's fractions first (`starter_check.md`).

## Verdict (fixed reading): **better than both, not safe to recommend**

| Condition | Reading | E17 | Holds |
|---|---|---|---|
| Mean fast BSE error, 12 fields x 3 seeds | below 2.13 pp (E15) | 2.09 pp | yes |
| Mean slow BSE error, 12 fields x 3 seeds | below 1.41 pp (E16) | 1.32 pp | yes |
| Wrong accepts, 12 fields, τ = 2.5 pp | 0 | 0/12 | yes |
| Wrong accepts, 11 VEGA3 fast BSE images, τ = 2.5 pp (for "safe to recommend") | 0 | 1/11 | no |

"Better than both" = the first three; "safe to recommend" = all four. Thresholds as written in the reading; the exact E15 and E16 values (2.1321, 1.4100 pp) give the same outcome.

## Headline numbers (starter-only / E15 / E16 / E17)

| Quantity | Value |
|---|---|
| Fast BSE MAE, 12 fields, mean of 3 trainings (pp) | 3.09 / 2.13 / 2.66 / 2.09 |
| Slow BSE MAE (pp) | 1.18 / 1.54 / 1.41 / 1.32 |
| Q980_9h_AC_Overview_Nital, fast BSE, three-seed mean signed error (pp) | -4.69 / -4.66 / -4.18 / -3.79 |
| Q980_9h_AC_Overview_Vilella, fast BSE, three-seed mean signed error (pp) | -4.00 / -3.21 / -1.47 / -1.40 |
| E12 τ = 2.5 pp, 12 fields: wrong accepts | 0 / 0 / 0 / 0 |
| E12 τ = 2.5 pp, 12 fields: accepted | 12 / 11 / 11 / 11 (of 12) |
| E12 τ = 2.5 pp, 12 fields: error, all fields (pp) | 1.97 / 1.78 / 1.71 / 1.73 |
| E12 τ = 2.5 pp, 12 fields: beam (x fast) | 7.25 / 3.08 / 7.25 / 5.17 |
| E12 τ = 2.5 pp, 12 fields: slow scans | 3 / 1 / 3 / 2 |
| E12 τ = 2.5 pp, 12 fields: largest accepted error (pp) | 4.69 / 4.66 / 4.47 / 4.70 |
| E12 τ = 2.5 pp, 35 other-microscope fast BSE: wrong accepts | 0 / 2 / 2 / 3 |
| E12 τ = 2.5 pp, 35 other-microscope: accepted | 27 / 32 / 26 / 33 (of 35) |
| E12 τ = 2.5 pp, 35 other-microscope: error, all (pp) | 5.13 / 3.55 / 5.29 / 3.70 |
| E12 τ = 2.5 pp, 35 other-microscope: beam (x fast) | 7.21 / 2.45 / 6.88 / 2.89 |
| E12 τ = 2.5 pp, 11 VEGA3: wrong accepts | 0 / 1 / 1 / 1 |
| E12 τ = 2.5 pp, 11 VEGA3: accepted | 8 / 9 / 8 / 9 (of 11) |
| E12 τ = 2.5 pp, 11 VEGA3: error, all (pp) | 10.57 / 6.51 / 11.36 / 6.69 |
| File 190 (VEGA3, Q980_9h_AC_Detail_Vilella): decision at τ = 2.5 pp | abstain / abstain / accept_fast / abstain |
| File 190: final signed error (pp) | +64.47 / +29.96 / +80.63 / +31.59 |
| Q980_9h_AC_Overview_Nital: light interior missed on the fast scan (%) | 81.3 / n/a / 77.8 / 76.0 |
| Q980_9h_AC_Overview_Vilella: light interior missed on the fast scan (%) | 37.7 / n/a / 11.6 / 11.2 |

Every wrong accept at τ = 2.5 pp, by name:
- starter-only: 12 fields: none. Other microscopes: none.
- E15: 12 fields: none. Other microscopes: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp (fast).
- E16: 12 fields: none. Other microscopes: files 190+189 VEGA3 XMH Q980_9h_AC_Detail_Vilella +80.63 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.02 pp (after slow).
- E17: 12 fields: none. Other microscopes: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -6.49 pp (fast); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -6.67 pp (fast); files 456+455 Helios G4 PFIB CXe AsCast_Detail_Nital -5.12 pp (fast).

Full tables (single views, τ sweeps, instruments, file 190, diagnosis, harm check): `tables.md`. Independent recomputation: `check.md` (`scripts/e17_check.py`). Training log: `logs/e17_training_log.csv`.

---
Written 2026-12-16T04:54:52-05:00 by `scripts/e17_summary.py`.
