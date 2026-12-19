# E17 evaluation code on a starter-only model (outer_Q980_9h_AC, seed 0)

Run before any E17 model was evaluated. scripts/e17_evaluate.py (the E15 prediction loop and the E16 diagnosis, imported) on a starter-only model, compared with the saved starter-only results (`results/e1_seeds012`, `results/e3/heldout.csv`, `results/other_sem/roi_results.csv`, `results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv`).

| Quantity | Rows compared | Exactly equal | Largest difference (pp) |
|---|---|---|---|
| E1 single-view fraction | 16 | 16 | 0.000000 |
| bse_low and fused bse_low+bse_high estimate (E3/E12 input) | 8 | 8 | 0.000000 |
| other-microscope fraction | 63 | 63 | 0.000000 |
| other-microscope fused fast+slow BSE fraction | 11 | 11 | 0.000000 |

Fusion modes identical: True.

## Item 4 (light and dark carbide interior, Q980_9h_AC Overviews)

| Overview, view | Pixels | Fresh map equal to cached map | Largest difference |
|---|---|---|---|
| Q980_9h_AC_Overview_Nital bse_high (seed 0) | 1048576 | 1048576 | 0.000000 |
| Q980_9h_AC_Overview_Nital bse_low (seed 0) | 1048576 | 1048576 | 0.000000 |
| Q980_9h_AC_Overview_Vilella bse_high (seed 0) | 1048576 | 1048576 | 0.000000 |
| Q980_9h_AC_Overview_Vilella bse_low (seed 0) | 1048576 | 1048576 | 0.000000 |

Starter-only diagnosis from the cached maps (three seeds), as the note that led to E16 (light / dark interior missed on the fast scan: 81 % and 38 % against 4 % and 1 %):

| Overview | Light interior missed (%) | Dark interior missed (%) | Rounds as the note |
|---|---|---|---|
| Q980_9h_AC_Overview_Nital | 81.29 | 4.05 | yes |
| Q980_9h_AC_Overview_Vilella | 37.66 | 0.63 | yes |

Every diagnosis column against the pilot's `shell_table.csv` (written with float32 rounding): largest relative difference 3.2e-08.

Diagnosis maps give the E1 fractions exactly: yes.

All checks passed: yes.
