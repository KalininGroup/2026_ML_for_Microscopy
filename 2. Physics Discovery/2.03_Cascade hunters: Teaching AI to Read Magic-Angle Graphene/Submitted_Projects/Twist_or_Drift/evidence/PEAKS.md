# What does each measured peak add to the material preference?

Follow-up to ATTRIBUTION.md. All panel and grid results used there are already known.
Here we measure dependence on specific features of the observed spectra. We do not
attempt to forecast a masked portion or to infer the structural angle from these masks.

Choose four groups for every measured map. In the exact range of the original fit,
assign each column to the nearest 0.1 in the nominal filling (ties toward the positive
side). Within a bin average the measured columns, remove a line in bias as in the
profiled loss, and smooth with a 1.5 mV Gaussian. Keep the highest local maximum at
least 2 mV inside both edges and with prominence at least 5% of the trace range.
A putative reset is a transition of at least 8 mV between consecutive such bins,
with no missing bin in between. This is a peak-switch diagnostic. It includes
changes in the dominant branch. It cannot certify a phase transition.

The primary mask assigns measured pixels up to 2 mV from this maximum to a group.
Give both bins of a putative reset first priority. Otherwise classify as pinned if
the maximum lies within 4 mV of zero or a side branch if beyond 6 mV. Leave every
other pixel in a fixed background including spectra without an eligible peak. Only
one labelled strip can occur in a column. Repeat without detrending, at a stricter
10% prominence / 10 mV jump / 1.5 mV strip, and with each primary mask cyclically
displaced by one third of the columns (integer floor, toward increasing gate).
The displacement preserves pixel count and energy distribution. It does not give
a null distribution.

For every subset of pinned, jump and side-peak pixels, add the indicated groups to
the fixed background. Fit all 86 materials under all 405,756 instrument settings
per map. Refit a line and a nonnegative amplitude using just the retained pixels
in each column. Divide residual sums of squares by the full observed energy after
projection of a line from the full column. This preserves relative units across
subsets and gives the original loss at full support. Combine the two views of a
device at the material level with equal weights and independent instruments.

For each panel and joint view, fix the full data preferred value of one parameter
(angle, dielectric or ratio). At each subset take the difference between the
minimum loss with the other values and the minimum at the preferred value, refitting
the remaining parameters on both sides. Compute exact Shapley increments over all
six orders conditional on keeping background. Report the signed background margin,
three contributions, leave-one-group-out changes, preferred material after omission,
and pixel counts including zeros. Compare with shifted masks. A horizontal or
vertical position effect alone need not be peak-specific.

Validate the primary calculation against literal per-mask least squares on a small
grid, check the exact attribution identities and compare every full-data profile
with the prior independent score (max discrepancy 5e-8). This study is descriptive.
There are four maps and two devices. No statistical test or new challenge prediction.
