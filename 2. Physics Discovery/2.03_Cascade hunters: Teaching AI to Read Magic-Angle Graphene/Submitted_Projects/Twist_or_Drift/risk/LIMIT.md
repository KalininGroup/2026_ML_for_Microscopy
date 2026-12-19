# Follow-up requested after the 11-of-12 calibration result

The user requested false alarms strictly below 5%. Our prior comparison
is frozen and remains a reported result. This additional study uses
fresh instrument draws on familiar simulated materials. No measurement
from the actual devices and no submission table enters.

Use BINARY's original survey weights and the same four detector banks.
Measure 24 paired replicates with seed 912830 on 44 origins, the three
fields, four drift levels, two renderers, 8 interventions, both original
and 2.5-fold target noise. Run both noise conditions for a given replicate
on the same GPU. Generate the score tables separately from choosing the
cutoffs. No fresh score or outcome is read until the primary policy is
fixed. The policy designer does not have access to these new data.

The primary policy will be Claude's one recorded rule built from the
912800 calibration and knowledge of the previous failure. Compare to
the prior NOISY two-cut rule, zero, and an independent scalar threshold
of 2.30 selected on BINARY as a simpler secondary control. Do not select
among them on these data. For each of the 12 field-by-background cells,
average rates across the 12 source dielectric and hopping families.
Require false alarms strictly below 5% and sensitivity at least 50% in
EVERY native cell under both noise conditions. Report the uniform check
separately. Report also the minimum sensitivity, maximum false alarm
rate, and the number of cells meeting the criteria. Family bootstrap
20,000 draws seed 912831, matched across all conditions, pointwise and
extreme-value intervals. A pass refers to point estimates in simulation.
It is not a population guarantee.

Count every pair: 24 x 44 x 3 x 4 x 2 x 8 x 2 = 405,504. Noise levels
are paired. The effective number of independent materials does not rise
with acquisition replicates. The classifier and score are unchanged.
