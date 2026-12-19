# E16 (post hoc): outer segmenters trained with painted carbide shells

> Post hoc for exactly the fields it is meant to fix (the idea came from the held-out errors); not a clean test. The starter-only models stay the headline. Choices fixed before the run: `logs/e16_choices_before_run.md`.

> E15 is shown only as a third column for reference: a different change (trained with extra PFIB and Zeiss images of the training specimens), not part of E16.

Checks before any E16 number was read: the E12 driver, fed the starter-only inputs, reproduced all 350 saved starter-only E12 sweep numbers; the starter-only numbers named in the design (3.09 pp, -4.69 and -4.00 pp) come out of `results/e1_seeds012`.

## Verdict (fixed reading): **helped**

| Condition for "helped" | Starter-only | E16 | Holds |
|---|---|---|---|
| Mean fast BSE error, 12 fields x 3 seeds, below 3.09 pp | 3.09 | 2.66 | yes |
| Q980_9h_AC_Overview_Nital: closer to the label (three-seed mean signed, pp) | -4.69 | -4.18 | yes |
| Q980_9h_AC_Overview_Vilella: closer to the label (three-seed mean signed, pp) | -4.00 | -1.47 | yes |
| No other field's three-seed mean error worse by more than 2 pp | - | largest change +0.53 (Q980_0h_WC_Overview_Nital) | yes |

"Did not help" = neither of the first two conditions holds; "mixed" = anything else that is not "helped". Field error = mean over the three seeds of |error|.

## Headline numbers (starter-only / E16 / E15)

| Quantity | Value |
|---|---|
| Fast BSE MAE, 12 fields, mean of 3 trainings (pp) | 3.09 / 2.66 / 2.13 |
| Slow BSE MAE (pp) | 1.18 / 1.41 / 1.54 |
| E12 at τ = 2.5 pp, 12 fields: wrong accepts | 0 / 0 / 0 |
| E12 at τ = 2.5 pp, 12 fields: coverage | 1.00 / 0.92 / 0.92 |
| E12 at τ = 2.5 pp, 12 fields: error, all fields (pp) | 1.97 / 1.71 / 1.78 |
| E12 at τ = 2.5 pp, 12 fields: slow scans | 3 / 3 / 1 |
| E12 at τ = 2.5 pp, 35 fast BSE other-microscope images: wrong accepts | 0 / 2 / 2 |
| E12 at τ = 2.5 pp, 35 fast BSE other-microscope images: coverage | 0.77 / 0.74 / 0.91 |
| E12 at τ = 2.5 pp, 35 fast BSE other-microscope images: error, all (pp) | 5.13 / 5.29 / 3.55 |
| Q980_9h_AC_Overview_Nital: light interior missed on the fast scan (%) | 81.3 / 77.8 / n/a |
| Q980_9h_AC_Overview_Vilella: light interior missed on the fast scan (%) | 37.7 / 11.6 / n/a |

Full tables (items 1 to 5 of the design): `tables.md`. Independent recomputation: `check.md` (`scripts/e16_check.py`). Training log: `logs/e16_training_log.csv`.

---
Written 2026-12-16T02:17:43-05:00 by `scripts/e16_summary.py`.
