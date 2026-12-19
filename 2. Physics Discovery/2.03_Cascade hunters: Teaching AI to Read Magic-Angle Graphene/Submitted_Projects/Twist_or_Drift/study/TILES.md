# Strict changes and disjoint windows

After learning the examples and after Claude's quantitative review, we
recount the 196 *overlapping* conditional crops. Distinguish:
- any move relative to the survey;
- at least two grid steps (0.04 degrees) from the survey;
- more than 0.02 degrees away from the nominal angle assigned to the source.

The third statistic borrows the challenge angle tolerance. It uses no
screening or hopping criterion and does not stand for a scored near hit.
The nominal CT-QMC angle is conditional. All windows come from the same
noiseless map in each case.

As a stricter control, form a new partition of the survey's pixels.
Use the same nearest-filling simulation and nearest-filling inversion
as in the main narrative. The wide view has 161 by 65 samples.
Drop the final bias and gate sample. Cut each axis into quarters. This
gives 16 disjoint 40 by 16 pixel rectangles, with no overlapping edges,
but with very different energy content. Unlike nested central windows,
some do not contain zero bias. Repeat with the first sample dropped
instead of the last, independently for each axis (four partitions).
The first is primary. Do not mix partitions to claim independence.

Use both the independently fitted instrument of the main diagnostic and
its known settings, and both native and uniform source support. Include
the off-grid 1.05-degree IPT control as well as both on-grid controls.
The main descriptive question is whether more native CT-QMC tiles than
native matched off-grid IPT tiles are beyond the 0.02-degree band.
Keep counts even when the answer is no. Reconstruct the selected full
and held-out tile losses in CPU float64. No change to prior study rules.
