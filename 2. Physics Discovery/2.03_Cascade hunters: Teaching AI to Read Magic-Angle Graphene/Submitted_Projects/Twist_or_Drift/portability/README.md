# Can we remove a mismatch between physical models?

The estimator can subtract a smooth background within each measurement column. Here it also removes the components along three spectra of differences between solvers. Those directions are estimated only at the reference material, 1.05°, screening 6 and ratio 0.8. The placebo uses the same fields reflected in energy. We judged the method by whether these directions generalize to other materials and other solvers.

**The test rejects transfer.** Projected fits are closer on Wong and worse on Oh. The order of the two device angles reverses. None of the four measurements falls within the residual range of its simulated controls. On eight other materials, projection increases the mean twist error and reduces the slope of estimated against true twist. This follow-up never changed either prediction table.

## Read the evidence

- The [main protocol](PROTOCOL.md) was fixed at 23:32:47 UTC on 17 December, before the projected estimates. The reference angles were already known to the team. An interrupted background process had completed one unprojected fit. All fits were run again from the beginning.
- [K3](ADDENDUM_K3.md), on 16 separate spectra for eight other materials, was fixed at 23:39:32 UTC before the first K3 run. The list of inputs contains hashes of the original compressed archives, which can vary with recomputation.
- [Corrected results](../results/portability/summary.json), [K3](../results/portability/k3_summary.json), [double-precision check](../results/portability/double.json), [independent summary](../results/portability/review.json).

## Correction after the first fit

A column-by-column least-squares calculation differed from the first implementation by 0.220 on the high-resolution Wong scan. The cache reused solver differences based on the length and endpoints of the filling vector. It assigned only eight keys to 18 bytewise distinct grids. Eleven of 86 candidates inherited differences from numerically different filling rows. Signed zeros accounted for ten other byte mismatches.

The [original projection](history/portfit.py) is retained solely to identify the code in FREEZE.json. The corrected import uses the full grid as the key. Its [receipt](history/updated.utc) predates the rerun. The paths in that receipt refer to the current source files here. Protocol, controls, seeds and thresholds stayed fixed. The raw spectrum arrays and intermediate fits are excluded. The initial result of 0.050705° and the corrected 0.0488275° lead to the same decision. The corrected run is a sensitivity analysis after the angles were available. The [first summary](../results/portability/history/summary.json) retains hashes of the original inputs for provenance. Only corrected per-map scores are distributed for recomputing the test.

The corrected explicit least-squares comparison had maximum column discrepancy below 0.0000023. Independently refitting all four scans with double-precision scoring and clearing the direction cache at every call recovered all four projected triples exactly. The retained per-column scores for the bootstrap use the same compact single-precision storage. Two independent computations on different GPUs agreed on all control records for the first and fourth scan geometries.

From the project root, run `python portability/review.py results/portability --verify` to repeat the numerical checks on the saved estimates. The [research workflow](../REPRODUCE.md) covers the full rebuild.
