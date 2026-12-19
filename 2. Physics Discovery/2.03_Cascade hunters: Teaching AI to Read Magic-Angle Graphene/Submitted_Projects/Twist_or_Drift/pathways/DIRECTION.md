# Does the direction of numerical continuation matter?

Exploratory solver study, declared after observing the forward scans and a
large raw spectral sensitivity at filling 1.8 on one 1.03 degree CPU/GPU
comparison. No inference of physical hysteresis. Hold the sealed estimates
unchanged. All electronic settings here are the same LMF approximation and
lattice as the matched 11.6 K run.

## Interventions

At each of the 86 original materials run the following paths. Keep 0.1
increments, 6 samples along each BZ axis as in the kit, the same retry and
best-iterate rules, broadening and stopping criteria. U0 is the existing
independently solved default ascending sweep in thermal_grid. U is ascending
from filling 0 to 4 with a dedicated mixing stream at each filling. In U use
seed 202612170 + round(10 nu) on the first attempt. The standard retry seeds
stay fixed. D starts from the saved U state at +4, solves +4 again and then
walks down to 0. D uses exactly the same per-filling mixing streams as U.
In both directions upstream continuation uses the returned state even if
the flag is false. If the forward calculation terminates before 4, use its
highest saved state and start the descent there, recording that change.

Run the U/D pair in advance at 1.05 degrees, epsilon 6, ratio 0.8 as a code
check. Repeat at this point and at the six grid angles 1.00 to 1.10 with
the same epsilon and ratio using starting seed 202612670. Record failed
attempts, early stops and all omitted states. Require the same fixed-input
CPU replay and convergence thresholds as in the thermal study for all
retained rows, with absolute filling error strictly below 0.0002. Enumerate
missing or failed trajectories. No search over initial states for a better fit.

## Readouts

For each material match U0, U and D at every common valid filling 0 through
3.5. Require at least 28 of 36 common rows per material for the principal
analysis. Compute total variation between total f+c spectra, smoothed with
1.5 meV Gaussian then normalized over ±40 meV. Compare D vs U against U0 vs U.
Use a 0.05 TV threshold to define a substantial difference. Primary outcome
is the mean within-material difference of fractions exceeding this threshold,
averaged within and then over dielectric/ratio families. Draw 20,000
bootstrap resamples of the families using PCG64(17182214). Flag a
direction effect if the increase is at least two percentage points and the
central 95% interval excludes zero on the positive side. This concerns
grid sensitivity to numerical initialization. Families are related and
the bootstrap is descriptive.

Report absolute TV, changes in the electron occupation nf and chemical
potential, fractions above threshold by filling, excesses for unsmoothed
and 3 meV smoothed spectra and for f alone. Show sensitivity to including
all converged common pairs without the minimum-row rule and to 0.025/0.10
TV thresholds. On the seven fixed points, require common rows across all
four controlled paths. Compare within-direction differences across streams
with between-direction differences within streams. Check the reference
also against the CT-QMC total at matched rows in the same window,
conditional on the calibration assumptions of the thermal study.

Finally fit the original four measurements with each of U0, U and D after
restricting all three to identical rows per material and applying the
pre-existing eligibility rules to that restriction. Use all mutually
eligible materials, with the strict restriction as a sensitivity. Use
identical panel losses, independent instruments, shared material within a
device, full-data angle plus both directions of buffered block prediction.
No fitting to the authors' reported angles. Do not select direction by loss.
This study separates algorithm dependence from physical claims. Different
converged iterates need not indicate different physical phases.
