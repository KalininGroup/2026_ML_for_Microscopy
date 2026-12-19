# Which directional disagreements survive a tighter calculation?

Follow-up to DIRECTION.md and ENERGY.md. We have already seen the
reference angle pilot, convergence counts and the 0.25 meV spectra
and distances. Of the 86 original materials, 52 have U, D and U0
states passing all row-level checks at BOTH 2.0 and 2.8. The U-D
gap exceeds 0.05 in 42 of these at 2.0 and in 24 at 2.8. No new
tight restart of one of these materials has been run under this plan.
No fit to a measured sample. This is a question about numerical paths.

Use all 52, including cases with very small initial gaps. At each
material apply condition P from ENERGY.md to the four saved U and D
states at the two fillings. The finer solver step is 0.125 meV with
broadening fixed at 0.25 meV and momentum length 6. Keep the 600
iteration cap, mixing 0.12, scalar root tolerance 1e-6 and both
residual thresholds of RESTART.md. Independently validate the
upstream lattice, filing a failure when the next unmixed residual or
filling error fails its bound. Compare total spectra as in ENERGY.md
on the original grid, and score native-grid TV for sensitivity.

Primary question: on strictly validated four-state sets, does the
fraction of TV gaps above .05 become larger at 2.8 than at 2.0?
Give each of the 15 dielectric/ratio families equal weight and average
over valid materials in that family. Use paired family resampling,
20,000 percentile draws with seed 912713. Call a reversal supported
only with at least 30 complete sets in at least ten families, a
positive lower 95% limit for the difference and a negative original
difference on exactly the same sets. Report missing states and
adversarial lower and upper limits for the full selected 52.
Report also the retained fraction of original splits and new splits.

A secondary check on the finer step Q (0.0625 meV) uses one material
from each family among the 52. Select the angle nearest 1.05 degrees,
breaking a tie by the smaller integer angle in hundredths. Show
agreement of the binary flags on verified P-Q pairs. No substitution
for a failed material. Publish the outcome regardless of sign. This
does not determine thermodynamic stability or constitute an independent
sample of experimental devices.
