# Controlling false alarms under several simultaneous changes

Follow-up to MIXED.md. The original 48 test materials revealed elevated false
alarm rates. **For this study only** these 48 become calibration data, including
their outcomes. Their results are not used to fit any of the eight frozen
networks. The former development cut and zero are comparators. No scored
challenge prediction is being changed.

## New test

Compute two disjoint catalogues A and B at 11.6 K using the LMF lattice GPU
path and independent CPU check. Each has 48 materials. Theta starts at 1.005
or 1.015 degrees and increments by .02 for four nodes. Epsilon starts at 4.25
or 4.75 and increments by 1 for six nodes. The hopping ratio starts at .725
or .775 and increments by .1 for two nodes. A and B do not share even one
coordinate with each other, the first cube or the training grid. Interpolate
Hamiltonians, solve spectra. Apply the same convergence and eligibility
checks as MIXED. A source must have all vertices of at least one signed
(.02,2,.1) cube. Report count, identities and support of any exclusions.
Use eight repetitions on each source, all eight interventions, four drift
conditions, both native and uniform filling support, field both33. Use
PCG64 with seed 912436 and index in A followed by B, same sign draw and
measurement generation as combinations.generate. Do not select among
repetitions or spectra based on angle scores.

## Lock

Use the original eight mixed-change networks and mean-logit odds of a
change in angle. Lock their weight digests and a single cut: take the
maximum empirical 96th percentile (NumPy higher) of negative scores across
all four material backgrounds and both renderers in the first 48. Declare
positive above this threshold. This cut does not use the true state of
either material at inference. The extra percentage point is a pragmatic
margin and gives no coverage guarantee. The old cut and zero remain in
all comparisons.

## End points

On native support, for each of the three changed backgrounds separately
(epsilon, hopping, both), compute source-family mean false positive rate
and sensitivity. A family fixes epsilon and ratio. Give each source within
a family equal weight. Primary success requires **all three** false
positive rates at most 5% and **all three** sensitivities at least 70%.
These are empirical targets. Supply paired percentile ranges by resampling
families within each catalogue (20,000 draws, PCG64 seed 912437, 95%,
descriptive). Report the unchanged background, both catalogues separately,
drift and uniform support as stress checks. Include conditional macro ROC
area to distinguish transfer of ranking and of a decision threshold.
No modifications based on these 96 can be evaluated as primary here.
