# Frequency resolution after the restart test

This is a numerical follow-up after the 6 and 12 momentum meshes of
RESTART.md. The filling 2.8 separation survived both momentum meshes and
the stricter convergence tests. At 2.0 the two paths still disagreed.
At 1.8 the denser mesh collapsed the gap. It is not yet clear whether
these results depend on the 0.25 meV frequency step used by the solver.

Keep the five fillings, two pilot states, temperature, tightening and
600 iteration limit of RESTART.md. Use a constant 0.12 mixing fraction.
Interpolate the two original complex self-energies linearly to a finer
mesh, checking that the values at every original sample are unchanged.
Leave the density matrix and chemical potential intact. Both seeds
have identical frequency-dependent numerical treatment. Run each of
the following settings at all five fillings with the same upper and
lower frequency limits.

* P: step 0.125 meV, broadening 0.25 meV, momentum length 6.
* Q: step 0.0625 meV, broadening 0.25 meV, momentum length 6.
* R: step 0.125 meV, broadening 0.25 meV, momentum length 12.
* S: step 0.125 meV, broadening 0.125 meV, momentum length 6.

As before, check every converged state on the original CPU implementation,
then check the residuals of the next unmixed update. Include failures.
Use the same 0.25 meV reporting grid for TV as the main study. Repeat
directly on the denser grids as a check on the comparison itself.

The question is whether at 2.8 a TV gap greater than 0.05 persists on the
two finer frequency meshes at constant broadening (P and Q), with both
states passing the independent residual check. Examine R and S separately.
A disagreement is evidence of sensitivity to numerical initialization,
not evidence of a stable thermodynamic phase. All values are conditional
on this model, code and discretisation.
