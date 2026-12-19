# Protocol: cutoff losses and the match radius, against repeated-scan truth

17 December 2026, written and hashed before the sealed frames were scored for these two experiments. Rohitdutt Pujari, challenge 1.18. The truth, the blocks and the evidence score are those of the [parent study](../PROTOCOL.md), whose files are unchanged.

## Why

The parent study passed its registered test, and two checks made afterwards limited it. Every real spacing there was lost to the 1 px link and none to the cutoff, so cutoff losses were not tested. And the pass depended on leaving out candidates with an endpoint 2 to 3 px from a column. These two experiments address those two limits and nothing else. After them the question is closed, whatever they show.

## What has already been seen

- Everything listed in the parent protocol, and the parent's results on Zhang blocks 3 to 19 and on the Vasudevan and Duscher stack, including the post hoc bounds: if every band candidate were real, 51% of real spacings would be kept.
- For experiment A, the pilot on blocks 1 and 2. A sweep of cutoffs from 0.25 to 0.70 there showed that smoothing drops almost no real column at 0.25 and the most at 0.55 to 0.60. [pilot.json](pilot.json) holds the pilot at 0.55: 931 cutoff-loss candidates, 805 of them real; 136 returned when filtering first, 133 of them real; the evidence score at its pilot threshold cleared 55% of the spurious ones.
- No sealed frame has been scored at a cutoff other than 0.25, and none with a match radius other than 2 px.

## Experiment A: cutoff stress

The starter is run three ways at a cutoff of 0.55 instead of 0.25: on the raw image, with its own smoothing, and on an image filtered first. Sigma, minimum distance and everything else stay as shipped. This cutoff was chosen from the pilot to create cutoff losses. It is not the starter's setting, and the experiment tests the mechanism, not the shipped pipeline.

Candidates are raw nearest-neighbour spacings longer than 1 px with at least one endpoint unlinked after smoothing. A candidate is a **cutoff loss** if every unlinked endpoint has a smoothed-map maximum below the cutoff within 2 px. Truth and exclusions are the parent's, with the 2 px match and the 2 to 3 px band.

**A1, the return rule.** Among cutoff losses whose unlinked endpoints all reappear within 1 px when filtering first, the share that are real. It **passes** at 90% or more with the lower end of the 95% interval at 85% or more. This is the bar the rule missed in `rule-118`, where it reached 36% on synthetic images. Also reported: the share of real cutoff losses that the rule returns.

**A2, the evidence score.** Among cutoff losses, real spacings kept and spurious ones cleared at the threshold in [pilot.json](pilot.json), the 1st percentile among real pilot cutoff losses. It **passes** at 95% kept and 80% cleared with lower interval ends of 90% and 70%. The pilot cleared 55%, so a fail is expected and is reported as one. Raw confidence, the cutoff margin and pair length are scored the same way. The shipped tool is left out because its model was fitted at 0.25.

Primary cohort: Zhang blocks 3 to 19, intervals from 10,000 resamples of blocks, seed 118. The Vasudevan and Duscher stack is secondary, with intervals over its five test frames and no pass or fail.

## Experiment B: match radius

The parent's primary outcome is rescored at the shipped 0.25 cutoff with a match radius of 1.5 px and of 3 px, each with no ambiguous band, and the parent's evidence threshold unchanged. Edge and unconfirmed-node exclusions stay.

- Reported for each radius: real kept, spurious cleared, intervals, and whether the 95% and 80% bar is met.
- For real spacings, the absolute difference between the raw spacing length and the distance between the two matched consensus columns, as a median and a 90th percentile, for spacings the score keeps and for those it clears.

The result is **robust to the radius** if the bar is met at both radii. If it is not met at 3 px, the parent's pass is reported as holding only for detections within 2 px of a column. The post hoc bounds make that the likely outcome.

## Gates

As in the parent: a block is scored with at least 15 reference and 3 test frames registered and 95% of lattice nodes confirmed. Experiment A is reported as not testable if fewer than 10 Zhang blocks pass or if fewer than 200 cutoff losses are found.

## Limits known in advance

The parent's limits all apply: one field of view per series, perfect bulk crystal, lattice truth, thresholds from the same acquisition, starter finder only. In addition the 0.55 cutoff is artificial, the sealed frames have been scored once already at 0.25, and experiment B was designed after its likely answer was seen.

## Reporting

Every outcome is reported as it falls. No further experiment on this question follows.
