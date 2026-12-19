# Portability protocol: solver-direction projection for the real-device twist angle

Frozen 17 December 2026 (UTC stamp and file hashes in `FREEZE.json`), before any projected fit of a measured scan
and before any registered control was run. Post-seal, exploratory: the measured angles of both devices (1.06 and
1.13 degrees) and the sealed estimates are already known to the author of this protocol. No measured angle, density
proxy or measured intensity is used to build, train or select anything below. The measured angles are read by
`run.py analyze --labels` only, after every fit is written. The sealed CSV files, existing source and earlier
protocols are not modified; all new files live in `portability/`.

## Question

The sealed full-shape estimator gives a 4-scan angle error of 0.06065 degrees and loses to the constant 1.05 (0.045).
Parameter-space offset corrections did not transfer. Is there a part of the spectral structure that carries the
angle and is insensitive to the many-body solver, so that it can be transported to a device, or should the estimator
abstain?

## Mechanism (one, fixed)

Solver-direction projection. At the single reference material (1.05, 6, 0.8), 11.6 K, three solver-difference fields
are available: d_k(nu, w) = S_k - S_IPT for k = CT-QMC (total weight, row integral matched over |w| <= 75 meV),
HF and HF2 (same conduction weight as the template variant). In every gate column these fields, rendered with the
same broadening and energy shift as the candidate template, are projected out of both the measured column and the
template together with the linear background, and the misfit is 1 - max(0, partial correlation)^2. Nothing else
changes: 86-member library, sealed `CONFIG` (nuisance grid, top-32, 0.25-filling blocks, 2000 resamples, seed
20261217), bootstrap-mean estimate. Nothing is shifted in parameter space and no angle is assigned to any solver in
the estimate. Assumption put at risk: the solver difference at one material is, column by column, a direction along
which other materials and real devices also differ from IPT.

Matched placebo: the same fields mirrored in energy, d_k(nu, -w). Same norms, smoothness and number of directions;
by particle-hole symmetry it is the solver difference of filling -nu, i.e. the wrong filling association.

## Known-target diagnostics (simulations; `run.py controls --panel g`, g = 0..3)

Rendered with the public forward model in the field of view of each scan, distortions of `scripts/real_synth.py`
(3.5 % white noise, lever arm +-4 %, origin +-1 V, ...), seed sequence [912701, g, index]; bootstrap 500 resamples,
seed 912702, top-8.

- K1 retention. The 9 off-grid IPT runs inside 1.00-1.10 (one acquisition per geometry, in-model conduction weight):
  slope of estimate against true angle, MAE, for plain / projected / placebo. The 4 boundary runs (0.96, 0.98, 1.12,
  1.14) are reported separately (clipping at the grid edge is expected).
  Gate G1: slope(projected) >= 0.75 * slope(plain) and MAE(projected) <= MAE(plain) + 0.010.
- K2 held-out solver family at the reference (target 1.05), total weight, two paired acquisitions per geometry
  (same instrument and noise for IPT, CT-QMC, HF, HF2): CT-QMC maps fitted with D = {HF, HF2}; HF and HF2 maps
  fitted with D = {CT-QMC}; each against the placebo of the same D and the plain fit. Statistic A = mean absolute
  deviation from 1.05, averaged over the three tests.
  Gate G2: A(projected) <= 0.5 * A(plain) and A(projected) <= A(placebo) - 0.002.
  The in-sample ceiling (D contains the tested solver) is reported and never used as evidence.
  Because the target is the grid centre, a collapse to the centre could mimic success; that is what the placebo
  and K1 are for.
- G3 domain, label-free, per measured scan: projected misfit of the scan <= largest projected misfit among the six
  solver-swap control maps of the same geometry, and projected misfit < placebo misfit on the scan.

## Scored test on the four measured scans (`run.py real`, then `run.py analyze --labels`)

Primary statistic: mean absolute angle error of the projected estimate (D = all three fields) over the four scans.
Comparators: constant 1.05 (0.045), sealed estimate (0.06065; the D-empty path must reproduce the sealed table),
placebo projection, shrinkage prediction 1.05 + lambda * (sealed - 1.05) with lambda = K1 slope ratio, and for the
"shared material" idea a device-level joint bootstrap (each scan keeps its own instrument, equal weight per scan)
against the plain average of the two scans.

Real gates: R1 MAE below sealed; R2 MAE below constant; R3 no device with a larger mean error than sealed; R4 mean
within-device disagreement not larger than sealed; R5 device contrast (Oh - Wong) larger than sealed (+0.0320; a
mechanical shrinkage to the grid centre can only reduce it) and MAE below placebo; R6 MAE below the shrinkage
prediction.

Verdict TRANSPORTABLE only if G1, G2, G3 on all four scans and R1-R6 all hold. Otherwise ABSTAIN, with the failing
gates listed and the break-even distance from the grid centre (= A(projected) of K2): below that distance a constant
guess is at least as good as the estimator even inside the validated domain. A lower real MAE without the gates is
reported as exploratory and is not a success. Four scans of two devices are two units, not four.

## Forecast written before the runs

G1 passes with a slope ratio near 0.8-0.9; G2 fails (held-out solver family removes less than half of the bias);
measured scans stay outside the simulated misfit range; projected 4-scan MAE between 0.045 and 0.061; verdict ABSTAIN.

## Already seen before the freeze (disclosed)

Code smoke test `smoke.py` on three synthetic maps in the Wong low-resolution geometry with seed 7 (not a registered
control): no-direction path identical to `chreal.engine` (difference 0); in-sample projection on one CT-QMC map
1.0225 -> 1.0521 and on one matched IPT map 1.040 -> 1.0457. No held-out-solver result, no off-grid retention result
and no projected fit of a measured scan existed at the freeze.

## Reporting

Every gate, every failure, missing geometries (a geometry whose controls are not finished counts as G3 not passed),
coverage, and the second computation (`run.py check`: explicit least-squares partial misfit in NumPy float64 for
the three best candidates of each scan and variant; full NumPy float64 refit of one scan; sealed-table parity).
K3 (off-centre HF/HF2 materials supplied by Codex) is run only if supplied, after the freeze, with this code.
Resources: GPU 1 and one CPU thread.
