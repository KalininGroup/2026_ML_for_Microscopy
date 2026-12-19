# Train for sweep reversals, then interpolate to held-out angles

Post hoc rescue after the observed path failures and the scalar threshold
audit. That audit tested unchanged scores. Here we train new detectors.
The same solver grid informed the design. This is a conditional simulation
test, not independent evidence about physical measurements.

Use only simultaneous signed cubes with all eight vertices on the common
supports from PATH_EFFECT. Train on sweeps with angles 1.00, 1.02, 1.08
and 1.10 degrees, test on 1.04 and 1.06 degrees. For every cube, require
both source and all targets to be in the same split. Check disjointness.
Some original source angles and parameter families may lose all valid
directions. The precise split is made from the solver availability and
the above angle rule, never from test detector outputs.

Supply two training rosters of 2,880 blocks (23,040 pairs) on exactly
matched source materials, interventions, instruments and noise. Always
use UA for the survey. Use U0 for the target in the reference bank.
In the adaptation bank change the target to DA for half the blocks,
balanced within view and drift. Use schedule() with seed 912810, and
the same two architectures, four seeds each, schedule and loss as for
the mixed-change classifier. Hash both fitted banks before evaluation.
Do not score from identifiers or calibration metadata.

Evaluate both methods with new matched draws (seed 912811, six replicates)
on U0 and DA against the same source UA survey. Report native and uniform.
Within each source dielectric-ratio family, average ROC area over the three
changed backgrounds (epsilon, hopping and both), then average equally across
families. Co-vary arms, paths and conditions within a family bootstrap,
20,000 draws, seed 912812. Primary success requires on native DA a gain
of at least .05, lower 95% bound above zero, and no loss larger than .03
on native U0. Also report zero-cut error rates for unchanged material
and three changed backgrounds. Treat alarm control as a separate objective:
in native DA test whether both average false calls are <=5%, with >=50%
sensitivity on the three changed backgrounds. No threshold tuning.
Quantify this separately on U0 and on uniform renders. No claim that an
unseen path, model, or a new dielectric family will be handled safely.
