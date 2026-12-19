# Can a numerical path be mistaken for a twist change?

Follow-up study specified after seeing the results of DIRECTION.md,
PAIRED.md and RESCUE.md. No classification of these path changes has
been performed. Uses the same 86 LMF coordinates seen in other numerical
tests. This is a counterfactual stress on known coordinates. It does
not estimate out-of-sample performance on measured devices.

Fix the survey to continuation U from DIRECTION.md. Generate all
targets from U (self), U0 (a different initialization stream, same
direction) or D (reversed trajectory with the same per-filling stream
as U). In every arm retain only the same converged and CPU-validated
fillings across all three trajectories of a material. Require the
eligible screen of DIRECTION.md for each of the 8 corners of the
signed intervention cube. Count before scoring gives 78 eligible
materials, 56 starting points in 11 dielectric/ratio families and
136 complete signed cubes. Repeat the test on uniform filling samples.

Use exactly the eight-way treatment and matched acquisition process
of MIXED.md. Six replicates, seed 912730, four drift settings,
two renderers. Redraw measurement errors for every target condition,
holding those errors fixed across numerical paths. Classify with
the locked original eight-network detector and the mixed LMF/HF2
detector from RESCUE.md. No updating of weights or thresholds.

Primary question, native renderer. Is the false positive rate of
the original detector at the natural zero threshold at least five
percentage points higher for D than U0, with a positive lower bound?
Pool the three cases in which another material parameter changes
and angle does not. Average within each starting family first, then
equally across families. Report 20,000 paired family bootstrap
percentile limits at 95 percent, seed 912731. Report both the
stable background and the three changes separately, the sensitivity
and the within-family angle AUC. Include the conservative frozen
threshold from PLAN.md for the original detector only. Compare the
mixed detector at zero on exactly the same examples. For sensitivity
restrict to sources, targets and drifts fully supported in both
renderers, removing a complete eight-way block if any member exceeds
the measurement support. Make no claim of independent samples at
pixel, drift, alternative or repeated-measure level. A positive
finding would be a vulnerability to a simulation choice. It could
not establish which state occurs in an experiment.
