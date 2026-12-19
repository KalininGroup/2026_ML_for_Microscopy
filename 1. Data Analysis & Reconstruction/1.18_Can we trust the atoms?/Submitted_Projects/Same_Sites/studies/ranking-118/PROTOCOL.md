# Protocol: does a label-free score rank the spacings that survive smoothing by their error?

17 December 2026, written and hashed before any held-out frame was scored for this outcome. Rohitdutt Pujari, challenge 1.18.

## Question

The challenge lead suggested one more test of the warnings: take a continuous score, drop the least trusted spacings first, and plot the error of the spacings that remain against the share retained. Compare with a simple baseline, the lower starter confidence of the two detected endpoints. Fix settings on development data and report unmeasurable spacings separately.

The earlier repeated-scan study ([repeat-118](../repeat-118/README.md)) asked a different question. It took spacings that lost an endpoint after smoothing and asked whether they were real. This study takes the spacings that are still measurable after smoothing and asks how wrong they are.

## What has already been seen

- Zhang et al. series S2_2, blocks 1 and 2 (frames 25 to 74), are the development data. Everything below was fixed on them. [dev_rows.json](dev_rows.json) holds every row that was seen.
- Blocks 3 to 19 were scored twice before, in repeat-118 and its stress test, for a real-or-spurious label on spacings that lost an endpoint. The spacing error of surviving spacings was never computed on them. They are held out for this outcome and they are not blind: the images, the detections and the evidence score's behaviour on lost spacings are known.
- The Vasudevan and Duscher stack was scored once in repeat-118 in the same way.
- Seven scores were looked at on the development blocks: evidence, lower endpoint confidence, cutoff margin, the shipped tool score, the larger endpoint shift between raw and smoothed, the change in spacing between raw and smoothed, and neighbour agreement. Three more were tried and dropped: a fitted amplitude over residual noise, and rank sums of evidence with margin and with margin and confidence. None beat evidence alone by more than 0.0001 px in the summary below.

## Data and truth

Data, registration, lattice, labels and gates are those of repeat-118, imported from `repeat118.py` without change. In each block of 25 frames, positions 2, 7, 12, 17 and 22 are test frames and the other 20 give the aligned mean.

- A raw detection is real if it lies within 2 px of a lattice-confirmed column of the mean and is the nearest detection to it. Detections near the edge, between 2 and 3 px, or near an unconfirmed node are excluded.
- A raw nearest-neighbour spacing longer than 1 px is **real** if both endpoints are real and on different columns, and **false** otherwise. Spacings with an excluded endpoint are counted and left out.
- A spacing is **measurable** if both raw endpoints have a partner within 1 px in the starter's smoothed detections, and **lost** otherwise. Lost spacings are counted by kind and reported separately. They do not enter the curves.
- **Reference spacing**: the distance between the two confirmed columns in the mean of the 20 other frames. **Error**: the absolute difference between the smoothed spacing and the reference spacing, in pixels (15.625 pm per pixel).
- **Loss**: the error capped at 2 px. A false spacing has no reference and takes 2 px. The cap equals the matching distance.

The reference comes from an average of noisy frames and a centre of mass. It is a truth for spacing in the mean image and carries its own error. Scan distortion in a single frame counts as error here.

## Scores

All are computed from the single raw test frame and the starter's output. Higher means more trusted.

- **Primary: evidence**, as in repeat-118, column width 3.0 px. Chosen because it had the lowest development summary of the single scores (0.738 px against 0.789 for the margin and 0.848 for confidence).
- **Baseline 1: lower endpoint confidence**, the baseline the challenge lead named.
- **Baseline 2: cutoff margin**, clipped to −0.25 to 1.75, the best simple signal in earlier studies.
- Reported without a rule: the shipped tool score, a random order and the oracle order.

Signs are fixed as written. Nothing is refitted.

## Curve and summary

All measurable spacings of the scored blocks are pooled and ranked once, as a single threshold would do. Ties are broken by a fixed shuffle (seed 118). The curve gives the mean loss of the top k spacings for k from 1 to n. The summary is the mean of that curve over k (area under the risk-coverage curve, AURC, in px). Also reported: mean loss at 50%, 80% and 90% retained, and the gain, (random − score) / (random − oracle).

## Primary outcome

Zhang blocks 3 to 19 that pass the gates of repeat-118, pooled.

Evidence **beats the baseline** if its AURC is lower than that of the lower endpoint confidence by at least 5% of the baseline's AURC, and the 95% interval of the paired difference excludes zero. Intervals come from 10,000 resamples of blocks, seed 118.

If fewer than 10 blocks pass the gates the study is reported as not testable.

## Secondary outcomes

1. The same rule against the cutoff margin.
2. **Real spacings only.** The same curves on measurable real spacings, where the loss is the error itself. This separates ranking by precision from finding false spacings. Evidence is said to rank precision only if its gain is at least 0.10 and the lower end of its interval is above zero. Otherwise the write-up says the score finds false spacings and does not rank precision.
3. Sensitivity of the primary comparison to caps of 1 and 3 px.
4. A binary form: a spacing is unreliable if it is false or its error exceeds 1.5 px (the 90th percentile of error among real development spacings). Area under the ROC curve for each score.
5. The Vasudevan and Duscher block, same analysis, no rule. One block gives no interval.
6. Counts of lost and excluded spacings by kind, and the share of real spacings that stay measurable.

## What will be reported whatever happens

Every number above, the curves for evidence, both baselines, random and oracle, and this protocol unchanged. A null result is reported as a null.
