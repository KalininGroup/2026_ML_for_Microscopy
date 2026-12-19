# Can training on the harder interaction restore detection away from its grid?

The earlier test on familiar coordinates showed a pronounced failure of
transfer. For the native renderer mean conditional AUC was 0.982 on LMF
and 0.554 on HF2. The model was trained on LMF alone. Use those results for
development and freeze this check before the first off-grid HF2 run.
Nothing here may change an official prediction or any prior classifier.

## New physical test

Run HF2 at the same 48 interior materials as the earlier 48-member cube.
Use the same equations as interaction/FIELDS.md and the same CPU validation
at converged states. The coordinates and original LMF maps are familiar, but
all new HF2 solutions, rendering draws and test predictions are unseen.
Require full signed cubes in the common eligible subset for LMF and HF2.
On the original 86 coordinates take the complete cubes that satisfy the
matched eligibility rule of risk/FIELDS.md. Use these for *training only*.
No trial on the new HF2 maps before the new networks are frozen.

## Methods and exposure budget

Compare the existing ensemble of eight fixed mixed-change networks with two
new ensembles each trained on exactly 23,040 pairs, with identical architecture,
32 epochs, four seeds and two views of the survey as in specificity/MIXED.md.
Arm A uses equal draws from eligible LMF and HF2. Arm B uses HF2 only. The
two training tables have the same sources, directions, instrument, noise
seeds, supports and drifts. Use one of the eligible sources as uniformly
as possible (frequency differs by at most one); independently permute
presentation order each cycle. Balance native and uniform support and the
four drifts. Retain all eight interventions per acquisition block. Use seed
912620. Freeze state hashes. The frozen LMF comparator has a different roster
of centres, so the clean comparison of training strategies is A versus B.
The new training arms can share the earlier LMF predictions only as context.

Measure both solvers on every complete common source using 6 fresh replicates
with all 4 calibration drifts and both supports and matched randomness across
solvers. Use seed 912621. No learned threshold. Primary statistic is the equal
average over the three changed backgrounds of the mean within-family ROC area
for the angle flag under native rendering. For each solver, resample entire
source epsilon/ratio families in pairs for the networks (20,000 percentile
draws with seed 912622 and two-sided 97.5% intervals for the two comparisons).
At least eight source families are required.
We will call A successful if A gains at least 0.15 over the frozen ensemble on
HF2 with a lower limit above zero, reaches 0.85 on HF2, and loses at most 0.05
on LMF. Report the two contrasts and the results for B, uniform geometry and
the fixed zero cut, even on failure. Repeat after excluding common blocks
with an out-of-support endpoint. Do not select a new operating point.
This tests transfer among two simulators only. A successful result here
does not establish a reliable estimate on an experiment.
