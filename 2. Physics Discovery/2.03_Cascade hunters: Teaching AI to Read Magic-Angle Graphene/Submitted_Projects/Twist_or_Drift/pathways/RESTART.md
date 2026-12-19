# Can stricter iteration erase the largest directional disagreement?

This diagnostic specifically targets an observed failure of the 1.05°, 6, 0.8
pilot. It follows DIRECTION.md. The 1.5 meV smoothed total spectral TV
between U and D exceeded 0.05 at fillings 1.8, 2.0 and 2.8. The largest
value was 0.676 at 2.8. Include 2.7 and 2.9 as flanking controls.

Start from each converged controlled pilot state independently, warm at
the same filling, at the same 11.6 K and with all couplings unchanged.
Use a constant mixing fraction to remove random stream dependence. Keep
the upstream density-matrix rule. At every restart use at most 600
iterations, tolerances 0.0005 for relative self-energy and 0.00005 for
density change, and tighten the scalar filling search from 1e-4 to 1e-6.
Check final filling within 2e-6, verify the upstream CPU lattice at each
converged end state and independently reevaluate the next, unmixed IPT
update on that lattice. Keep failed simulations visible.

Run all five fillings with two starting states under each of four settings.
Primary is the original momentum mesh length 6 and mixing 0.12. Also use
0.06 and 0.20 with length 6 and 0.12 with length 12. Compare U and D only
if both pass the convergence, filling and CPU checks. Also mark a stricter
subset where the recomputed residuals still pass both tolerances. Measure
TV as in the pilot, absolute differences in chemical potential and
occupation, and identify which branch is closer to the conditional QMC
spectrum in the same window. No inference of a branch's stability from
which one is nearer an external measurement.

A persistent separation at 2.8 requires primary TV over 0.05 with small
recomputed residuals. Record if other mixings and the denser mesh preserve
this distinction. If both states collapse or fail, explicitly say so.
None of these choices will change the original analysis or forecasts.
