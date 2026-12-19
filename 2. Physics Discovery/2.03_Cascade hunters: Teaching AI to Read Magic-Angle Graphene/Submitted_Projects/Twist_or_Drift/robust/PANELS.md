# Can an estimator trained on simulated distortions travel between solvers?

Post-seal exploratory extension, 17 December 2026. All five experimental
reference angles are already known. The first paired correction results
and the 1.05-degree controls are known. The 680-result transfer test is
running. The original task estimates and all previous estimators stay
fixed. Use no measured values, experimental angle labels or official
test items in model training or selection. No choice between estimators
by real errors. No fit to the CT-QMC anchor.

## Methods

Reuse the unchanged ordinary and distortion-trained ensembles from
robust/TRANSFER.md on the Wong survey and Oh zoom. For Wong high
resolution and Oh survey fit two more pairs of ensembles using precisely
the same prescription, reducing the gate dimension to 80 equally spaced
indices rounded to the closest column. Use the actual bias axis throughout.
Generate on this reduced native grid for training, and select exactly these
columns on full maps for evaluation. This also stresses noise transfer.
Use 128 acquisitions per template and the original seed sequence indexed
by panel, 4 network seeds and 36 epochs. Report the expectation of the three
labels under the arithmetic mean of four softmax distributions. No new
temperature scaling and no angle-specific offsets. These scores are not
posteriors with a measured coverage guarantee. The primary method is the
distortion-trained ensemble. Ordinary training is a comparator. Lock all
weights for all four geometries before computing new predictions.

## Test of the mechanism

Render the independent matched LMF and HF2 48-member lattice used by
risk/RESCUE.md (positions absent from training in all three material
coordinates). Use every common eligible coordinate, not just vertices
in full cubes. Use four geometries and four independent acquisitions each.
Use holdout/bias_control.py synth with [912642, panel, material index, draw],
lexicographic index over the 48 planned points. Use total spectral weight
and identical instrument and noise seeds in the two schemes.
This is stricter than the training prior on the conduction weight.
Primary statistic is mean absolute angular error (MAE) on HF2, averaging
over geometries, acquisitions and materials. Compare the distortion-trained
to the ordinary ensemble, with entire dielectric and hopping families as
units of the paired percentile bootstrap (20000 draws, seed 912643).
Require a positive lower 95% limit for improvement, lower MAE than fixed
1.05 degrees, and no loss over 0.003 degrees on LMF for an overall pass.
Also compare to constant 1.04 degrees (centre of the test lattice).
Include the signed bias, large errors above 0.03 and other coordinate MAEs.
Group summaries describe these materials, not independent devices.

On the exact 680 synthetic controls of holdout/BIAS.md, use the same maps
as the original physical fit and report estimates for both ensembles under
both interactions. Also run the original 1.05-degree paired controls
for these four geometries. These supplementary results are diagnostic.
Record the physical and learned winners separately. Do not mix them.

## Exploratory measured application

Report all four original measurements for both methods. Evaluate the
primary method against all four gates in holdout/BIAS.md, including the
paired disagreement test, with no bias correction. Report across-seed
spread separately from disagreement. Include an independent check of
logit reduction and coordinate averaging. The labels were already known,
so a pass cannot be evidence of blind generalization. A failure is useful
even if the within-simulator stress test favours a neural estimator.
