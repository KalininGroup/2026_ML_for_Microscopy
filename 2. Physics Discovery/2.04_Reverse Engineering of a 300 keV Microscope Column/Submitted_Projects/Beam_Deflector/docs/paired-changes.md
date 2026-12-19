# How large were the gains and losses?

This is a descriptive split of a completed, paired practice comparison. No models were trained or selected on the split. Both methods saw the same images from the same 63 virtual microscopes. Positive values in the first row favor our full model. The second row is error **removed**, so positive also favors our full model.

| Comparison with displacement regression | Improved | Mean improvement among improvements | Tied | Declined | Mean deterioration among declines | Net mean over all 63 |
|---|---:|---:|---:|---:|---:|---:|
| Overall score, full minus regression | 51 | +0.00158941 | 0 | 12 | −0.00086717 | +0.00112149 |
| Mean absolute deflector-position error removed | 42 | 234.56 µm less | 2 | 19 | 74.03 µm more | 134.05 µm less |

The average positive score change was 1.83 times the magnitude of the average negative change. For position, the corresponding ratio was 3.17. Neither is a percentage improvement in the overall model. The two rows split the instruments in different ways. A lower composite score is a relative decline, not a failed calibration.

For the overall score, 51 × 0.0015894054 minus 12 × 0.0008671667, divided by 63, gives 0.0011214869. This reproduces the prespecified paired mean. The 95% whole-microscope bootstrap interval for the mean difference is +0.000658 to +0.001669. For position, 42 × 234.5634 minus 19 × 74.0264, divided by 63, gives 134.05 µm (95% interval 79–196 µm). Rounding the published means before subtraction can give a slightly different last digit.

We verified the existing archive digest and checked the official score components, all eight method means, tolerances and signed counts against the frozen aggregate files. Ties use the original threshold of 10⁻¹² in the raw scoring units (mm for axial errors). The analysis exports group summaries only. Separate means conditional on outcome are descriptive. They say nothing about which future microscope will gain or lose.

[Aggregate split](paired-summary.json) · [Original score and error summaries](../study/evidence/recovery/assessment/summary.csv) · [Whole-panel contrasts](../study/evidence/recovery/assessment/contrasts.csv) · [Methods](../study/science/METHODS.md)
