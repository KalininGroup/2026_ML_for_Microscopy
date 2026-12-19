# Can a single energy scale transfer between devices?

17 December 2026 UTC. This is post hoc. The individual-panel losses from
TRANSFER, the Choi comparison and the Split finite-volume test are known.
At Choi a simple fixed 0.75 dilation was better than the correction learned
from CT-QMC. We have seen the measured twists. They are never used in
selection. Keep all earlier predictions, candidate sets and criteria.

Compare the unmodified model against the fixed 11.6 K CT-QMC Split map,
simple fixed symmetric dilations from 0.45 to 0.95 in increments of 0.05,
and two choices of scale. A unit dilation is the unmodified model. Use
finite-volume spectral transport for every non-identity transformation
with the same measurement and two buffered test masks as holdout/rebin.py.
For each material, keep all three training losses, choices and held-out
losses for each scan. At Wong and Oh choose one common material for both
views on training columns. Permit independent instrument parameters for
each view. A single scale must apply to the entire device. On Choi use the
primary lock-in peak convention and tip weights. Replicate with RMS and
the primary weights, and repeat without sharing material between scans.

1. Predict a device's data by choosing a scale using *only* the other two
devices. For each of the 12 symmetric scales including identity evaluate
mean buffered test loss on those two, weighting devices equally and each
view within a device equally. Break exact scale ties toward one. Use the
chosen scale for both folds of the reserved device. On that device refit
the unknown material and instruments only on training columns and report
the held-out error.
2. Select scale, material and instruments on training columns of the
device itself. Predict the held-out columns.
3. For each fixed transform report all three device-specific gains relative
to the raw library. Compare against (1) and (2) without treating the best
possible choice on a device as an estimate of out-of-sample performance.

Primary descriptive target: method 1 improves held-out loss by at least
0.01 on *each* of the three devices with shared material and peak lock-in,
and by a positive amount on each in the two sensitivities. Report the two
held-out shifts separately, their average and the full-data point angles.
Never report three devices as a population study. A decrease in spectral
loss alone does not establish a more accurate twist or a mechanism.
