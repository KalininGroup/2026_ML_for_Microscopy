# Is the numerical split local to exactly 2.8?

17 December 2026. A targeted follow-up after the strict restarts and
fresh continuations, including an unexpected gap near 0.710 in one
fresh Q calculation at filling 2.9. The original, coarsely initialized
strict restarts at 2.9 do not separate, and three fresh pairs are
incomplete there. The 2.8 pairs were successful on every mesh.

## Matched experiment

Start each run directly from either of the two residual-checked
**fine** solutions at 2.80 for its own mesh in direction_fine.
Measure whether they reach distinct solutions at a nearby filling.
Set the target once. No sequential continuation, interpolation between
seed states or use of the outcomes to choose a new start. Cover both
signs and distances .02, .04, .06, .08, .10, .12. Use all four settings
P,Q,R,S in ENERGY.md (96 scheduled solves) with the same strict fixed
mixing, chemical potential tolerance and 600 iteration cap as the
original fine restarts. No rescue for a failure. Keep the 2.8 comparison
separate. Re-evaluate the final lattice and one unmixed fixed-point
update independently on CPU. Keep the same conditions as restart.py,
including strict filling error below 2e-6 and next-step tolerances.
Report all nonconvergence and any ambiguous row explicitly.

## Fixed interpretation

Primary. Does the separation survive the smallest step in both
directions on P and Q? At each of 2.78 and 2.82 require both solutions
to pass all checks in both settings and normalized total-spectral
TV greater than 0.05 on the common 0.25 meV reporting grid
(1.5 meV Gaussian, ±40 meV). A row with either solution invalid is
inconclusive. One valid counterexample falsifies the conjunction.
Report R and S, native-grid distances, changes of chemical potential
and all larger steps as sensitivities. In particular ask if the earlier
Q observation at 2.90 is reproduced from 2.80. Report the contiguous
run of matching gaps from the centre for each mesh, stopping at
the first incomplete or smaller value. This is a grid of numerical
probes, not a phase diagram. It does not show two stable phases or
locate an equilibrium transition.
