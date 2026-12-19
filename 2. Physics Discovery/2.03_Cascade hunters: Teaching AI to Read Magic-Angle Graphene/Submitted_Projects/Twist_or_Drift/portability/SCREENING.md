# Does projecting solver differences recover dielectric screening?

A follow-up after the corrected K3 results. On 64 maps from eight
materials with orbitally resolved fields the same projection that
increased the angle MAE lowered the dielectric MAE from 0.616 to
0.377. These outcomes motivated the question. We will not reuse
those materials to score this test. No solution is fit to a label.

Use the 48 coordinates with twists 1.01, 1.03, 1.05, 1.07,
dielectric constants 4.5 through 9.5 in units of one and tunnelling
ratios .75 and .85. These spectra have already served as inputs to
change detection and, in part, angle prediction. No screening fit of
this design has been made. Retain the joint three-field eligibility
set of UNSEEN.md, using 47 materials with independently CPU-checked
spectra. Remove fillings that fail the fixed residual test on filling.
No refitting of the solver. No measured intensities in the fitting
data. Use the same four voltage geometries and known calibrations.

Exactly the K3 operator on each candidate spectrum (total spectral
weight, with nuisance values and noise matched by geometry and
material across fields) and the existing plain, three-direction and
energy-reflected fits. Include the CT-QMC-only projection and its
reflected counterpart as diagnostic alternatives. One instrument
draw per material and geometry, seed sequence [912751, panel index,
position in the full 48-point lexicographic grid]. Same bootstrap
(500 draws, top 8, seed 912702). No parameter or threshold search.

Primary comparison. Mean absolute error in epsilon over HF and HF2,
averaged equally across every source family of screening and ratio.
Within each family pool geometries, the two solvers and angles.
Require at least ten families and all four geometries. The full
projection must beat plain by at least 15 percent relative, beat the
reflected placebo and constant 7, and have a positive lower bound
for both absolute differences against plain and placebo. Use paired
family resampling with 20,000 draws (seed 912752, two-sided 97.5
percentile intervals for both comparisons). Require no deterioration
on either solver. Report mean errors by geometry and solver.

Secondary. Report the same accuracy measures for LMF, the unprojected
training convention, for the two other target parameters, and for
the CT-QMC-only projection. Also report calibration slopes, the
fraction of estimates inside one dielectric unit, and errors at
each screening value. Include comparison against the same three
constants (angle 1.05, epsilon 7, ratio .8) and report all five fits.
Separate screening discrimination from matching an absolute angle.
These are simulated materials. No real-device attribution or change
to the locked competition predictions follows from the test.
