# How often is a repeat worth its cost?

Post hoc follow-up after the 96-material risk test. That experiment found
2.15% false positives but only 72.01% sensitivity in the hardest native
condition. Its moderate and large drift subgroups were below 70%. All 96
materials and their results are now development data. Only the acquisition
draws in this test will be new. This is a conditional acquisition experiment,
not independent material generalization. Keep all eight classifiers and
the original submissions unchanged.

## Acquisition and rule

Construct a source and the same eight interventions with the native
solver supports. Generate one survey and one smaller view at the primary
both33 setting using the same distributions as MIXED and PLAN. For a
retest, retain the two materials and intervention, plus the *size* of drift.
Draw the entire instrument, calibration, signs, and independent noise again.
This assumes a fresh set-up, including a new survey of the source state,
which might be impossible on an irreversible transition. As a control, reuse
the entire original instrument and redraw only the measurement noise. The
first and second surveys have the same number of pixels; the two smaller
views match too. One repeat costs one complete extra pair.

Let z be the ensemble's log odds for angle change. If |z| <= 4, buy a
fresh pair and average the two scores equally. Otherwise retain z. Use
one threshold, calibrated in repeat_cut.py. On the first 96-material
experiment, pair observations of the exact source, target, intervention
and drift, varying replicate. Exclude identical replicates. The pilot
checked cut widths 3, 4, 5, 6 and 20; width 4 was the best compromise
between sensitivity and repeat fraction. The cut is the largest 96th
percentile (higher order statistic) of the negatives over four material
backgrounds and four drift sizes. Overlapping pilot pairs are used for
tuning only. The additional observations described here are never used
to tune settings.

## New simulation

PCG64 seed 912482. For each of 96 sources and eight new replicates draw
one signed intervention cube. For each of four drifts and eight corners
score the three paired acquisitions. Use the same frozen networks as
before, check their digests on load. This makes 24,576 new decision cases
and scores 73,728 measurement pairs. Reuse surveys across interventions
as before. Compute every branch to evaluate policies on the same cases,
then count only repeats requested by the policy. Keep all clipping flags.
A common-support stress check removes a whole matched block if any
constituent is outside filling support.

## End points

Compare the selective fresh policy against (a) the old single measurement
cut from PLAN, (b) a single acquisition at the new cut, (c) buying every
fresh repeat at that cut, (d) buying a repeat only for the same borderline
first scores but redrawing noise alone. The repeat rule sees no drift or
background labels. Weight source families equally. Report the average
repeat fraction over the balanced decision set, all four unpooled drift
sizes, both catalogues and a 95% descriptive family interval stratified
by catalogue (20,000 draws, PCG64 seed 912483).

Success requires the selective fresh policy to reach at least 80%
sensitivity and at most 5% false positives on each of the three changed
backgrounds (drifts pooled), spending at most 40% extra, and improving
mean sensitivity relative to (a) with a positive lower bound. Additionally
check whether all 12 changed-background by drift cells reach 75% sensitivity
and 5% false positives separately. This subgroup criterion is secondary.
We do not extrapolate cost or risk to experiments with unknown prevalence.
