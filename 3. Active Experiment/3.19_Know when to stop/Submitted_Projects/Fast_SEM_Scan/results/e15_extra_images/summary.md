# E15 (post hoc): outer segmenters trained with extra images from other microscopes

> A boxed add-on. The results trained only on the 48 starter images stay the headline; they are the comparison the challenge author asked for. Choices fixed before the run: `logs/e15_choices_before_run.md`.

## What changed

- Nine outer models (3 folds × seeds 0, 1, 2), the same settings and 4000 steps as before. In every batch of 8, 4 patches come from the starter images as before and 4 from the extra images.
- Extra images: Helios G4 PFIB CXe and Zeiss Gemini, BSE and SE, 10 kV, fast and slow dwell, of the fold's two training specimens only: 64 / 62 / 62 images for outer_AsCast / outer_Q980_0h_WC / outer_Q980_9h_AC, 94 different images in all. Never a view of the held-out specimen. VEGA3 and InLens were never trained on.
- The full list, by fold: `extra_images.csv` here (and the file IDs in the choices note). The code refuses any view of the held-out specimen when it builds the list, when it loads an image and before it predicts.

## Results: starter-only against E15

| 12 held-out fields | Starter-only | E15 |
|---|---|---|
| Fast BSE error, mean of 3 trainings (min-max), pp | 3.09 (2.43-3.60) | 2.13 (1.85-2.41) |
| Slow BSE error, pp | 1.18 (0.98-1.29) | 1.54 (1.36-1.64) |
| Fast SE error, pp | 5.31 (3.25-6.49) | 4.99 (4.00-5.81) |
| Slow SE error, pp | 2.19 (1.97-2.43) | 3.03 (1.73-3.72) |
| E12 at τ = 2.5 pp: wrong accepts | 0/12 | 0/12 |
| E12: accepted | 12/12 | 11/12 |
| E12: error, all fields (pp) | 1.97 | 1.78 |
| E12: beam (× fast scan) | 7.25 | 3.08 |
| E12: slow scans | 3 | 1 |
| E12: near misses (accepted, 3-5 pp off) | 3 | 3 |
| E12: largest accepted error (pp) | 4.69 | 4.66 |

| Other microscopes, 35 fast BSE images, E12 at τ = 2.5 pp | Starter-only | E15 |
|---|---|---|
| PFIB + Zeiss (24; seen by E15, new specimen): wrong accepts | 0 | 1 |
| PFIB + Zeiss (24; seen by E15, new specimen): accepted | 19/24 | 23/24 |
| PFIB + Zeiss (24; seen by E15, new specimen): error, all (pp) | 2.64 | 2.20 |
| VEGA3 (11; the only unseen instrument): wrong accepts | 0 | 1 |
| VEGA3 (11; the only unseen instrument): accepted | 8/11 | 9/11 |
| VEGA3 (11; the only unseen instrument): error, all (pp) | 10.57 | 6.51 |
| All 35: wrong accepts | 0 | 2 |
| All 35: accepted | 27/35 | 32/35 |
| All 35: error, all (pp) | 5.13 | 3.55 |

E15 near misses at τ = 2.5 pp: AsCast_Detail_Vilella -4.23 pp; Q980_9h_AC_Overview_Nital -4.66 pp; Q980_9h_AC_Overview_Vilella -3.21 pp.
E15 wrong accepts on the other microscopes at τ = 2.5 pp: files 186+185 VEGA3 XMH Q980_9h_AC_Overview_Vilella -7.90 pp; files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.26 pp.

## Read with care

- Post hoc: every starter-only result had been seen, including all errors on the other microscopes.
- PFIB and Zeiss are no longer new instruments for E15, so their rows test a new specimen only. Only VEGA3 (11 fast BSE images) is still an unseen instrument.
- Three specimens, 12 fields, and the other microscopes image the same 12 fields with the same label.

## Checks

- `starter_check.md`: the E15 evaluation code, run on a starter-only model, gives the saved starter-only fractions.
- The E12 driver, fed the starter-only inputs, reproduces all 350 saved starter-only E12 sweep numbers.
- `results/e15_e12/check.md`: a separate pandas script recomputes the E12 headline from the saved fractions.

Tables: `results/e15_e1/table.md`, `results/e15_other_sem/table.md`, `results/e15_e12/summary.md`. Training log: `logs/e15_training_log.csv`.
