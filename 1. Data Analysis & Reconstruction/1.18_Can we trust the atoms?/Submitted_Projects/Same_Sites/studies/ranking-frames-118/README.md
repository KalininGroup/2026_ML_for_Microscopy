# Does the score rank spacings on the ten experimental frames?

17 December 2026 · Rohitdutt Pujari · challenge 1.18 · [protocol](PROTOCOL.md) hashed before any score was computed on these frames ([lock](protocol.lock.json))

On the ten experimental frames the shipped warning tool warned on all 53 spacings that changed, so as a yes-or-no warning it was no guide. This study asks whether a continuous score still ranks the spacings that stay measurable after the starter's smoothing. It repeats [ranking-118](../ranking-118/README.md) on these frames with the same scores, loss and rule. Nothing was refitted or chosen here.

**Result.** The registered rule was met, but a check made afterwards shows the result is a border effect, so nothing is claimed from it.

- As registered: rejecting the lowest-ranked spacings first, the mean error over all coverages was 0.307 px for the evidence score against 0.438 px for the starter's lower endpoint confidence and 0.457 px for the cutoff margin. That is 29.8% and 32.7% lower, with both intervals clear of zero.
- Afterwards: all 64 measurable spacings with an endpoint outside the fitted references lie within one column spacing of the image border. The references stop short of the border, and the evidence window is clipped there. Ranking by distance to the border alone does better than the evidence score (0.254 px).
- On the 306 interior spacings, all of them matched to references, the evidence score is 4.3% below the confidence with an interval that includes zero, and 5.7% below the margin with an interval that just excludes it. That is weak ranking of precision, as in ranking-118.

The shipped tool score does not rank at all: it is worse than no ranking. Every figure here is agreement with fitted references.

![Error against retained coverage on the ten frames](curves.png)

## Counts

Raw nearest-neighbour spacings between detections, ten frames pooled. These are spacings between detections, so the counts differ from the 482 reference spacings of the earlier studies.

| | Matched to references | Not in the references |
|---|---|---|
| Measurable after smoothing | 407 | 64 |
| Lost after smoothing | 44 | 9 |

90.2% of the matched spacings stay measurable. Lost spacings are reported here and do not enter the curves.

## Error against retained coverage, all 471 measurable spacings

Loss is the error in px capped at 2 px. A spacing not in the references takes 2 px. Intervals are 95%, from 10,000 resamples of the ten frames.

| Ranking | Mean loss over all coverages (px) | At 80% retained | At 50% retained | Gain |
|---|---|---|---|---|
| No ranking | 0.466 | | | 0 |
| Shipped tool score | 0.485 [0.368, 0.618] | 0.471 | 0.513 | −0.06 |
| Cutoff margin | 0.457 [0.356, 0.574] | 0.468 | 0.489 | 0.03 |
| Lower endpoint confidence | 0.438 [0.360, 0.551] | 0.465 | 0.492 | 0.08 |
| Evidence, width 3.0 px | 0.307 [0.265, 0.363] | 0.404 | 0.314 | 0.46 |
| Evidence, scaled width | 0.297 [0.255, 0.361] | 0.352 | 0.282 | 0.49 |
| Perfect ranking | 0.123 | | | 1 |

Paired differences, evidence at 3.0 px minus baseline: −0.131 px [−0.210, −0.072] against the confidence and −0.149 px [−0.230, −0.070] against the margin.

The gain is the share of the distance from no ranking to a perfect ranking. The scaled width follows a label-free rule fixed in the protocol and makes little difference.

## Spacings matched to references only (407)

This separates ranking by precision from finding spacings that are not in the references. The mean error is 0.224 px and none exceeds the cap.

| Ranking | Mean error over all coverages (px) | Gain |
|---|---|---|
| Cutoff margin | 0.219 | 0.04 |
| Shipped tool score | 0.219 | 0.04 |
| Lower endpoint confidence | 0.209 | 0.11 [0.02, 0.18] |
| Evidence, width 3.0 px | 0.195 | 0.21 [0.08, 0.32] |

Evidence meets the registered rule for ranking precision (gain at least 0.10, lower bound above zero). Its lead over the confidence is small here: 0.0135 px, 6.5%, interval [−0.029, −0.003]. Most of the gain on all spacings comes from placing the spacings that are not in the references low in the ranking, and those all sit at the border.

## Sensitivity

With a cap of 1 px the evidence is 20.8% below the confidence and 24.0% below the margin. With 3 px it is 34.8% and 37.4%. All four intervals exclude zero.

## The border check

Run after the results were seen ([border.py](border.py), [border.json](border.json)). ranking-118 excluded detections near the image edge. This protocol did not, on frames 128 px wide with about 12 px between columns. "Interior" means both raw endpoints are at least one median column spacing of the frame from the edge.

| | Spacings | Not in the references | Evidence | Confidence | Margin | Distance to border |
|---|---|---|---|---|---|---|
| All measurable | 471 | 64 | 0.307 | 0.438 | 0.457 | 0.254 |
| Interior only | 306 | 0 | 0.183 | 0.192 | 0.194 | 0.244 |

Mean loss over all coverages, px. On all spacings the evidence is 0.053 px worse than the distance to the border [0.019, 0.094]. On interior spacings it is 0.008 px better than the confidence [−0.022, 0.003] and 0.011 px better than the margin [−0.023, −0.0001]. As a detector of the 64 spacings the distance to the border is perfect (area under the ROC curve 1.00) and the evidence reaches 0.72. Of the 407 matched spacings, 101 are not interior.

The protocol should have excluded the border as ranking-118 did. That is a defect of this protocol, found only after scoring.

## Other post hoc checks

From [posthoc.json](posthoc.json). They describe the registered result and are subject to the border check above.

- Per frame, the evidence has the lower mean loss than the confidence in 9 of 10 frames, and than the margin in 9 of 10. Frame 6 goes the other way.
- Of the 64 spacings not in the references, the lowest-ranked fifth by evidence holds 24. By confidence it holds 10, by margin 10 and by the tool score 9.
- As a detector of those 64, the evidence has an area under the ROC curve of 0.72. The confidence, the margin and the tool score are at 0.48, 0.49 and 0.45, which is chance.

## Limits

- No edge exclusion, unlike ranking-118. The border check above shows this decides the registered result.
- The references were fitted on the same image the score reads. Truth and score are not independent here as they were on repeated scans.
- Not blind. The frames are familiar from earlier studies, and the hypothesis follows the result of ranking-118. The evidence score had not been computed on them before the lock.
- Ten frames of 128 px from one data set, with no recorded pixel size. The intervals come from ten clusters.
- Fitted references. They may omit real columns, so some "false" spacings may be real. Reference fits also carry their own error.
- The unit is a spacing between detections. The earlier coverage figures count reference spacings.
- The evidence score needs a column width. The 3.0 px was fixed on another data set, where the spacing was 18 px against about 12 px here.
- The loss on matched spacings is capped at 2 px, as in the locked code of ranking-118. No error reached the cap.

## Reproduce

```sh
python -E -B studies/ranking-frames-118/verify.py
```

It checks the lock and the stored hashes and rebuilds `results.json` from `rows.json` byte for byte. `run.py` recomputes `rows.json` from the frames in `studies/identity/inputs/experimental`.
