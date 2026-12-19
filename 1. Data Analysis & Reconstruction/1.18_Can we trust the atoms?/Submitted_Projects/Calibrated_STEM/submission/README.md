# Submission files

Primary method: `fused` (frozen; see `frozen.json`). Official CSV contract
`image_id,x,y,confidence,image_confidence` (x = column, y = row, pixels).

| File | Content |
|---|---|
| `<dataset>__fused.csv.gz` | official predictions (one row per column; image confidence = calibrated predicted F1) |
| `<dataset>__fused.extras.csv.gz` | + `sigma_px` (calibrated 1-σ positional uncertainty per axis), `unsupported` (1 = not supported by raw data), `expected_f1` |
| `<dataset>__fused.erased.csv.gz` | raw-supported candidate columns that the method did not report |

Datasets: `experimental-test` (10 ParticleLocSeg images), `ladder-all-test` (4848 synthetic
test images), `wei-experimental-test` (94 Wei /raw images; post-freeze scale normalisation),
`experimental-dose-test` (60 binomially thinned experimental images; derived stress test).
Score with: `python -m atoms_challenge.cli evaluate --data data/prepared/<dataset> --predictions <file.csv>`.

**Post-hoc variant (declared, not the primary):** `<dataset>__fused-tb.csv.gz` — identical columns,
confidences and positions; only `image_confidence` ties are broken by the mean predicted
positional σ (`scripts/posthoc_tiebreak.py`, rule chosen on validation after freezing). It changes
selective (low-coverage) results only; see the README section "Post-hoc changes".

**Post-hoc variant (declared, not the primary):** `wei-experimental-test__fused-nn.csv.gz` — Wei
predictions with the post-hoc nearest-column scale estimator (`scale.column_spacing_peaks`,
frozen in `configs/scale_nn_frozen.json`, single run). F1 0.802 vs 0.767 frozen.
