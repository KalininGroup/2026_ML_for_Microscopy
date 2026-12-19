# Per-specimen results, wrong-stop rates, random upgrades and file IDs

Made by `scripts/report_tables.py` from the saved per-field rows; largest budget (B100). Counts are fields. "Wrong accept": accepted and more than 5 pp off. "Error, all" scores abstained fields with the estimate in hand. D2 seed 0 is D1 seed 0. D2, E9, E11 and E12 are post hoc.

## All 12 fields

| Policy | Seed | Accepted | Abstained | Wrong accepts, of all | Wrong accepts, of accepted | Error, all (pp) | Error, accepted (pp) | Slow scans | Beam (x fast) |
|---|---|---|---|---|---|---|---|---|---|
| Always fast BSE | 0 | 12/12 | 0/12 | 0/12 (0%) | 0/12 (0%) | 2.43 | 2.43 | 0/12 | 1.00 |
| Always fast BSE | 1 | 12/12 | 0/12 | 2/12 (17%) | 2/12 (17%) | 3.24 | 3.24 | 0/12 | 1.00 |
| Always fast BSE | 2 | 12/12 | 0/12 | 3/12 (25%) | 3/12 (25%) | 3.60 | 3.60 | 0/12 | 1.00 |
| Always fast + slow BSE, fused | 0 | 12/12 | 0/12 | 0/12 (0%) | 0/12 (0%) | 1.47 | 1.47 | 12/12 | 26.00 |
| Always fast + slow BSE, fused | 1 | 12/12 | 0/12 | 0/12 (0%) | 0/12 (0%) | 1.58 | 1.58 | 12/12 | 26.00 |
| Always fast + slow BSE, fused | 2 | 12/12 | 0/12 | 0/12 (0%) | 0/12 (0%) | 1.53 | 1.53 | 12/12 | 26.00 |
| Primary: preregistered rule | 0 | 12/12 | 0/12 | 0/12 (0%) | 0/12 (0%) | 2.20 | 2.20 | 1/12 | 3.27 |
| Primary: preregistered rule | 1 | 12/12 | 0/12 | 2/12 (17%) | 2/12 (17%) | 3.85 | 3.85 | 1/12 | 3.27 |
| Primary: preregistered rule | 2 | 12/12 | 0/12 | 3/12 (25%) | 3/12 (25%) | 4.42 | 4.42 | 1/12 | 3.38 |
| D1: BSE-only rule | 0 | 12/12 | 0/12 | 0/12 (0%) | 0/12 (0%) | 1.86 | 1.86 | 3/12 | 7.25 |
| D1: BSE-only rule | 1 | 11/12 | 1/12 | 0/12 (0%) | 0/11 (0%) | 2.13 | 2.39 | 3/12 | 7.25 |
| D1: BSE-only rule | 2 | 11/12 | 1/12 | 0/12 (0%) | 0/11 (0%) | 1.83 | 2.08 | 4/12 | 9.33 |
| D2: BSE-only rule, refitted per seed | 1 | 12/12 | 0/12 | 1/12 (8%) | 1/12 (8%) | 2.51 | 2.51 | 1/12 | 3.08 |
| D2: BSE-only rule, refitted per seed | 2 | 12/12 | 0/12 | 2/12 (17%) | 2/12 (17%) | 2.82 | 2.82 | 1/12 | 3.08 |
| E9: D1/D2 + extrapolation guard | 0 | 11/12 | 1/12 | 0/12 (0%) | 0/11 (0%) | 1.85 | 2.06 | 4/12 | 9.33 |
| E9: D1/D2 + extrapolation guard | 1 | 9/12 | 3/12 | 0/12 (0%) | 0/9 (0%) | 2.10 | 2.53 | 5/12 | 11.42 |
| E9: D1/D2 + extrapolation guard | 2 | 9/12 | 3/12 | 0/12 (0%) | 0/9 (0%) | 1.92 | 2.36 | 4/12 | 9.33 |
| E11: three trainings, SD <= 1 pp | all | 9/12 | 3/12 | 0/12 (0%) | 0/9 (0%) | 2.05 | 2.62 | 3/12 | 7.25 |
| E12: three trainings, range <= 2.5 pp | all | 12/12 | 0/12 | 0/12 (0%) | 0/12 (0%) | 1.97 | 1.97 | 3/12 | 7.25 |

## Per specimen (held out)

| Specimen | Policy | Seed | Accepted | Wrong accepts | Error, all (pp) | Error, accepted (pp) | Slow scans | Beam (x fast) |
|---|---|---|---|---|---|---|---|---|
| AsCast | Always fast BSE | 0 | 4/4 | 0/4 | 3.31 | 3.31 | 0/4 | 1.00 |
| AsCast | Always fast BSE | 1 | 4/4 | 1/4 | 3.87 | 3.87 | 0/4 | 1.00 |
| AsCast | Always fast BSE | 2 | 4/4 | 2/4 | 4.85 | 4.85 | 0/4 | 1.00 |
| AsCast | Always fast + slow BSE, fused | 0 | 4/4 | 0/4 | 1.79 | 1.79 | 4/4 | 26.00 |
| AsCast | Always fast + slow BSE, fused | 1 | 4/4 | 0/4 | 1.84 | 1.84 | 4/4 | 26.00 |
| AsCast | Always fast + slow BSE, fused | 2 | 4/4 | 0/4 | 1.67 | 1.67 | 4/4 | 26.00 |
| AsCast | Primary: preregistered rule | 0 | 4/4 | 0/4 | 3.37 | 3.37 | 0/4 | 1.38 |
| AsCast | Primary: preregistered rule | 1 | 4/4 | 2/4 | 7.81 | 7.81 | 0/4 | 1.38 |
| AsCast | Primary: preregistered rule | 2 | 4/4 | 2/4 | 7.81 | 7.81 | 0/4 | 1.69 |
| AsCast | D1: BSE-only rule | 0 | 4/4 | 0/4 | 2.30 | 2.30 | 2/4 | 13.50 |
| AsCast | D1: BSE-only rule | 1 | 4/4 | 0/4 | 2.71 | 2.71 | 2/4 | 13.50 |
| AsCast | D1: BSE-only rule | 2 | 4/4 | 0/4 | 1.88 | 1.88 | 3/4 | 19.75 |
| AsCast | D2: BSE-only rule, refitted per seed | 1 | 4/4 | 1/4 | 3.87 | 3.87 | 0/4 | 1.00 |
| AsCast | D2: BSE-only rule, refitted per seed | 2 | 4/4 | 2/4 | 4.85 | 4.85 | 0/4 | 1.00 |
| AsCast | E9: D1/D2 + extrapolation guard | 0 | 4/4 | 0/4 | 2.30 | 2.30 | 2/4 | 13.50 |
| AsCast | E9: D1/D2 + extrapolation guard | 1 | 3/4 | 0/4 | 2.71 | 2.97 | 2/4 | 13.50 |
| AsCast | E9: D1/D2 + extrapolation guard | 2 | 2/4 | 0/4 | 2.18 | 2.83 | 2/4 | 13.50 |
| AsCast | E11: three trainings, SD <= 1 pp | all | 2/4 | 0/4 | 2.60 | 3.60 | 2/4 | 13.50 |
| AsCast | E12: three trainings, range <= 2.5 pp | all | 4/4 | 0/4 | 2.40 | 2.40 | 2/4 | 13.50 |
| Q980_0h_WC | Always fast BSE | 0 | 4/4 | 0/4 | 1.06 | 1.06 | 0/4 | 1.00 |
| Q980_0h_WC | Always fast BSE | 1 | 4/4 | 0/4 | 1.30 | 1.30 | 0/4 | 1.00 |
| Q980_0h_WC | Always fast BSE | 2 | 4/4 | 0/4 | 1.25 | 1.25 | 0/4 | 1.00 |
| Q980_0h_WC | Always fast + slow BSE, fused | 0 | 4/4 | 0/4 | 0.92 | 0.92 | 4/4 | 26.00 |
| Q980_0h_WC | Always fast + slow BSE, fused | 1 | 4/4 | 0/4 | 1.03 | 1.03 | 4/4 | 26.00 |
| Q980_0h_WC | Always fast + slow BSE, fused | 2 | 4/4 | 0/4 | 1.07 | 1.07 | 4/4 | 26.00 |
| Q980_0h_WC | Primary: preregistered rule | 0 | 4/4 | 0/4 | 1.06 | 1.06 | 0/4 | 1.00 |
| Q980_0h_WC | Primary: preregistered rule | 1 | 4/4 | 0/4 | 1.30 | 1.30 | 0/4 | 1.00 |
| Q980_0h_WC | Primary: preregistered rule | 2 | 4/4 | 0/4 | 1.25 | 1.25 | 0/4 | 1.00 |
| Q980_0h_WC | D1: BSE-only rule | 0 | 4/4 | 0/4 | 1.06 | 1.06 | 0/4 | 1.00 |
| Q980_0h_WC | D1: BSE-only rule | 1 | 4/4 | 0/4 | 1.30 | 1.30 | 0/4 | 1.00 |
| Q980_0h_WC | D1: BSE-only rule | 2 | 4/4 | 0/4 | 1.25 | 1.25 | 0/4 | 1.00 |
| Q980_0h_WC | D2: BSE-only rule, refitted per seed | 1 | 4/4 | 0/4 | 1.30 | 1.30 | 0/4 | 1.00 |
| Q980_0h_WC | D2: BSE-only rule, refitted per seed | 2 | 4/4 | 0/4 | 1.25 | 1.25 | 0/4 | 1.00 |
| Q980_0h_WC | E9: D1/D2 + extrapolation guard | 0 | 4/4 | 0/4 | 1.06 | 1.06 | 0/4 | 1.00 |
| Q980_0h_WC | E9: D1/D2 + extrapolation guard | 1 | 3/4 | 0/4 | 1.24 | 1.59 | 1/4 | 7.25 |
| Q980_0h_WC | E9: D1/D2 + extrapolation guard | 2 | 4/4 | 0/4 | 1.25 | 1.25 | 0/4 | 1.00 |
| Q980_0h_WC | E11: three trainings, SD <= 1 pp | all | 4/4 | 0/4 | 1.21 | 1.21 | 0/4 | 1.00 |
| Q980_0h_WC | E12: three trainings, range <= 2.5 pp | all | 4/4 | 0/4 | 1.20 | 1.20 | 0/4 | 1.00 |
| Q980_9h_AC | Always fast BSE | 0 | 4/4 | 0/4 | 2.90 | 2.90 | 0/4 | 1.00 |
| Q980_9h_AC | Always fast BSE | 1 | 4/4 | 1/4 | 4.55 | 4.55 | 0/4 | 1.00 |
| Q980_9h_AC | Always fast BSE | 2 | 4/4 | 1/4 | 4.71 | 4.71 | 0/4 | 1.00 |
| Q980_9h_AC | Always fast + slow BSE, fused | 0 | 4/4 | 0/4 | 1.71 | 1.71 | 4/4 | 26.00 |
| Q980_9h_AC | Always fast + slow BSE, fused | 1 | 4/4 | 0/4 | 1.88 | 1.88 | 4/4 | 26.00 |
| Q980_9h_AC | Always fast + slow BSE, fused | 2 | 4/4 | 0/4 | 1.85 | 1.85 | 4/4 | 26.00 |
| Q980_9h_AC | Primary: preregistered rule | 0 | 4/4 | 0/4 | 2.16 | 2.16 | 1/4 | 7.44 |
| Q980_9h_AC | Primary: preregistered rule | 1 | 4/4 | 0/4 | 2.45 | 2.45 | 1/4 | 7.44 |
| Q980_9h_AC | Primary: preregistered rule | 2 | 4/4 | 1/4 | 4.21 | 4.21 | 1/4 | 7.44 |
| Q980_9h_AC | D1: BSE-only rule | 0 | 4/4 | 0/4 | 2.21 | 2.21 | 1/4 | 7.25 |
| Q980_9h_AC | D1: BSE-only rule | 1 | 3/4 | 0/4 | 2.38 | 3.15 | 1/4 | 7.25 |
| Q980_9h_AC | D1: BSE-only rule | 2 | 3/4 | 0/4 | 2.36 | 3.12 | 1/4 | 7.25 |
| Q980_9h_AC | D2: BSE-only rule, refitted per seed | 1 | 4/4 | 0/4 | 2.38 | 2.38 | 1/4 | 7.25 |
| Q980_9h_AC | D2: BSE-only rule, refitted per seed | 2 | 4/4 | 0/4 | 2.36 | 2.36 | 1/4 | 7.25 |
| Q980_9h_AC | E9: D1/D2 + extrapolation guard | 0 | 3/4 | 0/4 | 2.18 | 2.81 | 2/4 | 13.50 |
| Q980_9h_AC | E9: D1/D2 + extrapolation guard | 1 | 3/4 | 0/4 | 2.35 | 3.03 | 2/4 | 13.50 |
| Q980_9h_AC | E9: D1/D2 + extrapolation guard | 2 | 3/4 | 0/4 | 2.33 | 3.00 | 2/4 | 13.50 |
| Q980_9h_AC | E11: three trainings, SD <= 1 pp | all | 3/4 | 0/4 | 2.32 | 3.05 | 1/4 | 7.25 |
| Q980_9h_AC | E12: three trainings, range <= 2.5 pp | all | 4/4 | 0/4 | 2.31 | 2.31 | 1/4 | 7.25 |

## Random upgrades at the same beam

Slow scans given to random fields, the same number per specimen as the rule, every field answered. All assignments are enumerated, so there is no sampling seed. E12 uses the means of three trainings.

| Rule | Seed | Rule: error, all (pp) | Random: mean (best to worst) | Assignments | At least as good as the rule | Rule: wrong accepts | Random: wrong, mean (range) |
|---|---|---|---|---|---|---|---|
| D1: BSE-only rule | 0 | 1.86 | 2.07 (1.79 to 2.32) | 24 | 3 of 24 | 0/12 | 0.00 (0 to 0) of 12 |
| D1: BSE-only rule | 1 | 2.13 | 2.68 (1.97 to 3.10) | 24 | 3 of 24 | 0/11 | 1.25 (0 to 2) of 12 |
| D1: BSE-only rule | 2 | 1.83 | 2.57 (1.83 to 3.02) | 16 | 1 of 16 | 0/11 | 1.25 (0 to 2) of 12 |
| D2: BSE-only rule, refitted per seed | 1 | 2.51 | 3.02 (2.51 to 3.23) | 4 | 1 of 4 | 1/12 | 1.75 (1 to 2) of 12 |
| D2: BSE-only rule, refitted per seed | 2 | 2.82 | 3.36 (2.82 to 3.59) | 4 | 1 of 4 | 2/12 | 2.75 (2 to 3) of 12 |
| E9: D1/D2 + extrapolation guard | 0 | 1.85 | 1.97 (1.67 to 2.27) | 36 | 9 of 36 | 0/11 | 0.00 (0 to 0) of 12 |
| E9: D1/D2 + extrapolation guard | 1 | 2.10 | 2.43 (1.80 to 3.06) | 144 | 40 of 144 | 0/9 | 1.00 (0 to 2) of 12 |
| E9: D1/D2 + extrapolation guard | 2 | 1.92 | 2.60 (1.81 to 3.39) | 36 | 3 of 36 | 0/9 | 1.50 (0 to 3) of 12 |
| E12: three trainings, range <= 2.5 pp | all | 1.97 | 2.44 (1.81 to 2.85) | 24 | 3 of 24 | 0/12 | 1.25 (0 to 2) of 12 |

## File IDs: the 48 starter images (`data/selection.csv`)

These are the only images any model was trained on. The fold named after a specimen trains on the 32 images of the other two specimens and is tested on its 16; the inner models train on the 16 images of one specimen.

| Specimen | Field | bse_low | bse_high | se_low | se_high |
|---|---|---|---|---|---|
| AsCast | AsCast_Detail_Nital | 636 | 635 | 634 | 633 |
| AsCast | AsCast_Detail_Vilella | 240 | 239 | 238 | 237 |
| AsCast | AsCast_Overview_Nital | 630 | 629 | 628 | 627 |
| AsCast | AsCast_Overview_Vilella | 234 | 233 | 232 | 231 |
| Q980_0h_WC | Q980_0h_WC_Detail_Nital | 672 | 671 | 670 | 669 |
| Q980_0h_WC | Q980_0h_WC_Detail_Vilella | 276 | 275 | 274 | 273 |
| Q980_0h_WC | Q980_0h_WC_Overview_Nital | 666 | 665 | 664 | 663 |
| Q980_0h_WC | Q980_0h_WC_Overview_Vilella | 270 | 269 | 268 | 267 |
| Q980_9h_AC | Q980_9h_AC_Detail_Nital | 708 | 707 | 706 | 705 |
| Q980_9h_AC | Q980_9h_AC_Detail_Vilella | 312 | 311 | 310 | 309 |
| Q980_9h_AC | Q980_9h_AC_Overview_Nital | 702 | 701 | 700 | 699 |
| Q980_9h_AC | Q980_9h_AC_Overview_Vilella | 306 | 305 | 304 | 303 |

## File IDs: the 189 other-microscope test images (never trained on)

Full list with hashes: `results/other_sem/downloads.csv`. No ID is shared with the 48 above.

| SEM | Images | File IDs |
|---|---|---|
| Helios G4 PFIB CXe | 71 | 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530 |
| VEGA3 XMH | 47 | 135, 136, 137, 138, 139, 140, 141, 142, 159, 160, 161, 162, 163, 164, 165, 166, 183, 184, 185, 186, 187, 188, 189, 190, 551, 552, 553, 554, 555, 556, 557, 558, 575, 576, 577, 578, 579, 580, 581, 582, 599, 600, 601, 602, 603, 604, 605 |
| Zeiss Gemini | 71 | 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 735, 736, 737, 738, 739, 740, 741, 742, 743, 744, 745, 746, 771, 772, 773, 774, 775, 776, 777, 778, 779, 780, 781, 782, 807, 808, 809, 810, 811, 812, 813, 814, 815, 816, 825, 826 |
