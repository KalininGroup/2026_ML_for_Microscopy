# Do the finer meshes find two spectra without importing coarse ones?

After the finer-state restarts of ENERGY.md, both residual-verified solutions
at 2.8 still disagree (TV 0.668–0.688). By contrast, the gap at 2.0 shrank
below 0.002. Fine solutions obtained from coarse seeds may retain an artifact
of the initialization. Here we re-run four entire forward and backward
continuations on the finer settings P, Q, R and S in ENERGY.md.

Each starts at zero filling, without a saved self-energy. The only seed for
the descent is the corresponding forward calculation's last state,
as in DIRECTION.md. Use the same first-try random streams by filling,
same retry rules and same 11.6 K reference point. Run all same-input CPU
checks and the usual convergence and occupancy filters. Compare the
0.25 meV reporting grid TV of the two converged directions and the
distances to the prior strict fine restarts at matching settings.

At the target 2.8, ask whether both paths, generated independently of the
coarse sweep, differ by over 0.05 in P and Q, and whether both recover the
corresponding strict U and D branches to within 0.05 TV. Report R and S and
the four controls 1.8, 2.0, 2.7 and 2.9 separately. Report missing rows as
inconclusive. In addition show all matched fillings from 0 to 3.5. This
tests accessibility of fixed points under one initialization schedule,
not the uniqueness or thermodynamic stability of a phase.
