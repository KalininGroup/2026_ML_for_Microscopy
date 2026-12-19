# E23 prediction code on an E12 model (outer_AsCast, seed 0, 3 fast/slow pairs)

`scripts/e23_other_sem_predict.py --check`: the E23 inference path on a model whose other-microscope fractions E12 stored, compared with them. Run before any fresh model was evaluated.

| Quantity | Pairs | Exactly equal | Largest difference (points) |
|---|---|---|---|
| fast fraction (vs results/other_sem/roi_results.csv) | 3 | 3 | 0.000000 |
| slow fraction (vs results/other_sem/roi_results.csv) | 3 | 3 | 0.000000 |
| fused fast+slow fraction (vs E12 rows) | 3 | 3 | 0.000000 |
| reference fraction (vs E12 rows) | 3 | 3 | 0.000000 |

Fusion modes identical: True. Allowed difference: 0.02 points (reference fraction: exactly equal).

Device: cuda. Result: PASS (7 s).
