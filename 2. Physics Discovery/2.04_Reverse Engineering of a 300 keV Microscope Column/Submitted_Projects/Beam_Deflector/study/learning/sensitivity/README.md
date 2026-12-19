# Did more training data improve the axial estimate?

**The largest gain came early.** In an internal check using the original 32 development instruments, the two-feature correction cut the held-fold mean absolute height error by 0.100 mm between 8 and 28 training examples. The last step, from 24 to 28, showed no clear improvement. This diagnostic gives little reason to change the frozen model based only on more examples of the same kind.

| Instruments used for each fit | Height MAE with displacement alone, mm | Height MAE with displacement and radius, mm | Two-feature radial MAE, µm | Two-feature height error, 95th percentile, mm |
|---:|---:|---:|---:|---:|
| 8 | 0.4943 | 0.3910 | 28.63 | 0.765 |
| 16 | 0.4091 | 0.3154 | 24.15 | 0.620 |
| 24 | 0.4050 | 0.2873 | 26.68 | 0.589 |
| 28 | 0.3999 | 0.2906 | 25.21 | 0.578 |

## Why the last four matter

The primary diagnostic was the change in axial error from 24 to 28 training instruments. For the two-feature correction, 15 held instruments improved, one tied and 16 worsened after averaging over the four training orders. Mean absolute error **increased by 0.00331 mm**. Depending on training order, the difference ranged from a 0.01402 mm increase to a 0.00724 mm decrease. Meanwhile radial error fell by 1.48 µm on average. A better estimate of the camera residual need not improve the final physical estimate.

At 28, the two-feature correction improved mean axial error by 0.1093 mm over displacement alone. This development comparison is separate from the [63-instrument assessment](../../evidence/recovery/README.md). Repeated training folds cannot replace new validation instruments. These results do not predict what training on more than 32 instruments would do, or establish a gain in the official 52-property score.

## Design and caveats

The 32 instruments were already used to develop this correction. Eight fixed folds held out four whole instruments each. For every fold, four predetermined orders of the other 28 supplied nested subsets of 8, 16 and 24. The common 28-instrument set was fitted once. Each order was obtained by sorting eligible zero-based positions by the SHA-256 of `GEO-SIZE-20261216-v1/order/fold/index` with unpadded decimal substitutions and UTF-8 encoding. A position belonged to the fold given by its index modulo eight. The four orders overlap and their range is a sensitivity measure, not a confidence interval.

The training-only diagnostic used the original measured summaries, existing optical response grids and development gun parameters. It recomputed the centered ridge fits within every subset and kept the existing source estimate fixed. The physical inverse used the original automatic current rule. The study never opened validation or assessment cohorts, fitted new uncertainty scales, called the simulator or changed production files. Radial error is the mean absolute error over good views within each held instrument. Height error is the absolute difference in the physical axial estimate. Each instrument's errors were averaged over training orders before the median and tails were computed.

The 832 held predictions included one fallback for the two-feature method in one 16-instrument training subset. Its original point estimate stayed in the tally. Both methods reached a parameter boundary twice per 32 held predictions in each ordering at each size. Each method produced one error above 2 mm in its 128 predictions at size 8. None exceeded 5 mm. Repeated predictions for a column count as one instrument in the paired comparisons. The diagnostic took approximately 6.08 CPU seconds and required zero new images.

[Summary and tails](summary.csv) · [Results by order](orders.csv) · [Paired comparisons](paired.csv) · [Cost](cost.json) · [Training walkthrough](../README.md)

Positive changes in paired.csv indicate error saved by moving from the first named method or size to the second. Ties use an absolute tolerance of 10⁻¹⁰ in the displayed unit. In the supplied tables, `local` denotes the displacement-and-radius model. Gain errors are in mT per unit drive. Individual rows, labels, folds, response grids and fitted coefficients are withheld. The source and terminal SHA-256 digests were respectively `a97af2fc043f9a299477f53ab8f148d39f89eada867fbffbae853c87efaaeb0a` and `7c7b978463bb343400b7e87a320013b08b923f10e380b42ec1d630eae709a8b8`.
