# Protocol: a detector as the judge of cutoff losses

Rohitdutt Pujari, challenge 1.18. Written and hashed after the pilot on the two development blocks and before the rule was applied to any sealed block.

## Question

When the starter is run at a raised cutoff of 0.55, some spacings measurable on the raw image are lost. Some of those were real and some were spurious. Three earlier rules tried to tell them apart and missed the bar of 80% of spurious losses cleared: the evidence score (64.0%), the combined score (48.5%) and an any-of-three rule (72.2%) ([stress](../repeat-118/stress/README.md), [score-118](../score-118/README.md)).

The retrained ensemble of [wide-118](../wide-118/README.md) found 99.7% of the columns on held-out repeated scans with 12 spurious detections in 85 frames. This study uses it as a yes-or-no test in place of a score.

## Rule

A cutoff-lost spacing is kept as real when, for each of its two raw peaks, the retrained ensemble (cutoff 0.25, member vote 0.9, as registered) has a detection that is the peak's mutual nearest neighbour and lies within 2.25 px. Nothing else is read from the image.

## What has already been seen

- Everything in the stress study, score-118 and wide-118, including how the earlier scores behave on these same candidates. **This is the eighth use of Zhang blocks 3 to 19.** The candidates and their truth are those of the earlier studies, row for row; the run checks this.
- The pilot on Zhang blocks 1 and 2 ([pilot.json](pilot.json), [pilot_rows.json](pilot_rows.json)): 805 real and 126 spurious cutoff losses.
- **The radius was chosen on the pilot, and the result depends on it sharply.** A first attempt at 1 px kept 30% of the real losses, because a raw peak lies a median 0.94 px from the ensemble's detection. The truth of these studies matches a raw peak to a column within 2 px, so the search moved to that scale: 94.5% kept and 97.6% cleared at 2.0 px, 97.1% and 95.2% at 2.25 px, 99.1% and 84.1% at 2.5 px, 99.8% and 63.5% at 3.0 px. 2.25 px was taken as the smallest step that kept at least 95%. The truth itself calls a raw peak real within 2 px of a column of the 20-frame mean and spurious beyond 3 px, so part of this dependence is built into the labels.
- With the first weights of ensemble-118 the same rule gave 98.0% and 87.3% on the pilot, so most of the effect is the rule and not the retraining.
- The retrained ensemble has been run on the sealed blocks once, for the detector test of wide-118. Its detections were not compared with these candidates.

**Forecast.** Spurious losses cleared well above 80%. Real losses kept between 95% and 97%, so the rule may miss on that side: in the pilot the two blocks gave 98.5% and 95.9%.

## Test

The cutoff losses of the 17 sealed Zhang blocks at a cutoff of 0.55, as in stress experiment A.

**Rule J, the bar of stress A2 unchanged:** at least 95% of real cutoff losses kept and at least 80% of spurious ones cleared, with the lower ends of the 95% intervals at or above 90% and 70% (10,000 resamples of the 17 blocks, seed 118).

Reported with intervals and no bar: the paired differences from the evidence score at its threshold of score-118. Reported without a rule: the same rule with the first weights and with the vote off, the kept and cleared shares at radii from 1.5 to 3 px, the result per block, and the five test frames of the Vasudevan stack.

## What is claimed

If rule J is met, a denoising detector can decide whether a spacing lost to a raised cutoff was real on this kind of data, where three scores could not. The claim is limited to repeated scans of bulk SrTiO₃, to a radius chosen on two development blocks, and to labels that are themselves a distance rule. If it is missed, the failure stays open and is reported as a miss. The rule needs the trained networks; it is not a training-free score.

## Run

`judge118.py run` once (it refuses to overwrite its output), then `tally.py`. Deviations are listed in the README.
