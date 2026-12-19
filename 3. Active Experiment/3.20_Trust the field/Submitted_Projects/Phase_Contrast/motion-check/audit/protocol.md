# Software check before comparison

The demonstration includes exactly these six outputs on each of two paths: pool, global, local, elliptic5, template5, multiscale4. The controls and prior CPU neural export must match the frozen SHA-256 values. Scale factors are fixed from the permitted calibration grid, using the minimum supported changing error and the smallest multiplier at a tie. No trials, labels, hidden predictions or parameter arrays are opened.

Compare the full 128-square array bytes, dtype, centered derivatives in the 112-square interior and named methods against the unmodified source inference function. Inputs are 20 fixed, analytical histories without random draws, including the first four clean drawings and a range of independent object and reference frame phase offsets. Verify both the vectorized and single-image execution paths. The single-image path expands the feature arrays to preserve the numerical layout of the original 20-scene projection without implying extra acquisitions. A discrepancy fails exact parity. Keep any failed check and document its cause.

For methods outside the twelve comparisons, unrelated fitted coefficients are replaced by zeros. Their results are never used. This is a check of the included inference paths only. No full 55-method replication is attempted.
