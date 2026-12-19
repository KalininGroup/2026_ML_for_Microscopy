# Does the signed shape of the relaxed reference predict unseen spectra?

## Provenance and limits

Post-seal model criticism. Prior to this event there was exploratory work
on asymmetry in the supplied references, including the value of active
measurements and different signs of filling. We have inspected the measured
scans, know their author angles, and have seen failures of the IPT
approximation, CT-QMC timing corrections and energy rescaling. No reported
angle enters this test. Earlier work and the signed reference are not
independent data. The question here is whether the *orientation* of any
particle–hole asymmetry in the CT-QMC templates is informative for the
measured devices. It does not isolate a microscopic cause.

## Intervention

Use the total local spectra of cascade_plot_2 (unstrained) and
cascade_plot_3 (0.15 percent strain with relaxation), both symmetric phase
at 11.6 K, under the kit conventions. Sort both coordinates together.
Interpolate linearly onto the same filling grid from −3.95 to +3.95 by 0.05
and energy −110 to +110 meV by 0.25. For spectrum F define JF by
(F at −ν and −E) and S=(F+JF)/2. These operations apply *before*
the observation operator. Compare F, JF and S for each reference. Hold the
parameters inside each calculation fixed. Include a denser (0.025) grid
and a coarser one (0.10, endpoints ±3.9). Nearest filling selection may
tie, use the lower index. Report clipping. Use total spectra so there
is a single orbital-weight setting. Keep the four line widths, 117 bias
shifts and 289 gate maps of the original fit, with the Choi gate and lock-in
conventions of CHOI.md for that panel.

## Measured test

Use the five scans on three devices as in DILATION.md. For each scan use
the original bias and gate limits. Compare in both directions across
alternating 0.5-wide filling blocks, omitting 0.1 by each edge. In the
primary comparison use |ν| for assigning blocks, so a held-out position
and its mirror are withheld together under the nominal calibration.
Include the original signed folds and rerun after fixing the lever arm
and neutrality point to nominal. A device contributes equally to the
mean and each of its scans receives equal weight. Report conditional
no-clipping comparisons on the same held-out columns for all hypotheses.
Record the losses separately by sign of nominal filling. A scan with
only one sign cannot identify the symmetry of a device by itself.

Hypothesis: on the relaxed reference the correct orientation predicts
better than both JF and S on **every device**, by a device-average margin
of at least 0.01 against each alternative. Require the same sign of
the mean advantage on both alternate resolutions. Also compare to the
original unstrained spectrum and its two transformations. Test neither a
mixture weight nor a correction learned on the measured labels.

## Validation

Check the formulas for J and S, reconstruction of each reported winner
on CPU and exact invariance of all training decisions to replacing the
held-out data for one representative scan. For each reference and all five
geometries inject F, JF and S at the central calibration and a noncentral
one, both without noise and with random noise of scale 5% of the projected
signal rms per column. Reuse noise across hypotheses. Report ties, and
whether identity can be recovered when the truth is known. PCG64 seed
1570361. Count exact wins within a tolerance of 1e−8 on mean held-out
loss as tied. No physical interpretation if the data cannot resolve the
difference. Preserve all earlier challenge files.
