# A detector as the judge of cutoff losses

When the starter is run at a raised cutoff of 0.55, it loses spacings that were measurable on the raw image. Some were real and some were spurious. Three scores tried to tell them apart and missed the bar of 80% of spurious losses cleared: the evidence score (64.0%), the combined score (48.5%) and an any-of-three rule (72.2%) ([stress](../repeat-118/stress/README.md), [score-118](../score-118/README.md)).

This study replaces the score with a yes-or-no test. A lost spacing is kept as real when the retrained ensemble of [wide-118](../wide-118/README.md) has a detection within 2.25 px of both of its raw peaks. The [protocol](PROTOCOL.md) was hashed after a pilot on the two development blocks and before any sealed block was scored. Candidates and truth are those of the earlier studies, row for row.

## Result

The 17 sealed Zhang blocks: 5,908 real and 1,229 spurious cutoff losses. Intervals are 95%, from 10,000 resamples of the blocks. The bar is that of the stress study: at least 95% of real losses kept and 80% of spurious ones cleared, with lower interval ends of 90% and 70%.

| Rule | Real kept | Spurious cleared |
|---|---:|---:|
| Evidence score at its threshold | 5,848 (99.0%) | 786 (64.0%) |
| Detector as judge, retrained ensemble | 5,718 (96.8%; 96.3 to 97.2) | 1,186 (96.5%; 94.9 to 97.9) |

**Rule J: met.** The rule cleared 32.5 points more of the spurious losses than the evidence score at its registered threshold (29.0 to 36.6). It kept 2.2 points fewer of the real ones (1.9 to 2.6), and that difference matters for the comparison, as the next section shows. Both thresholds were cleared in 16 of the 17 blocks; the lowest block kept 94.3% of its real losses and the lowest cleared 82.5% of its spurious ones.

## The same comparison at matched retention

The comparison above is not like for like. The judge's radius was set where it kept 97.1% of the real losses of the pilot, close to the 95% edge of the bar. The three scores were held at thresholds that kept about 99%, so they cleared less. Run after the sealed test and without a rule, [matched.py](matched.py) gives each score the threshold that keeps the same 97.1% of the pilot's real losses and applies it to the sealed blocks:

| Rule | Real kept | Spurious cleared |
|---|---:|---:|
| Combined score | 5,647 (95.6%) | 731 (59.5%) |
| Evidence score | 5,736 (97.1%) | 934 (76.0%) |
| Any-of-three rule | 5,696 (96.4%) | 1,007 (81.9%) |
| Detector as judge | 5,718 (96.8%) | 1,186 (96.5%) |

At this retention the any-of-three rule also reaches 95% and 80% in its point values. So the three scores missed the bar at their registered thresholds, and one of them would have reached it at a threshold that gives up more real spacings. The judge still clears 14.6 points more than the best of them (96.5% against 81.9%) while keeping about as many. That gap, and not the 32.5 points above, is the fair measure of what the detector adds.

## What the rule is, and what it is not

It is not a reliability score, and the three misses stand as reported for the thresholds registered at the time. It needs trained networks, and it answers one question only: was this raw peak on a column?

It works because the truth of these studies calls a raw peak real when it lies within 2 px of a column of the 20-frame mean, and spurious beyond 3 px, and the ensemble's detections on a single frame sit close to those columns. The pass shows that a single-frame detector reproduces the column map of 20 frames well enough to make this call.

Three checks on that reading, without a rule:

| Judge, same rule and radius | Real kept | Spurious cleared |
|---|---:|---:|
| Starter's own detections (filter of 1 px, cutoff 0.25) | 95.2% | 78.1% |
| First ensemble of ensemble-118 | 96.7% | 90.8% |
| Retrained ensemble, vote off | 96.8% | 93.6% |
| Retrained ensemble | 96.8% | 96.5% |

The starter's own detections as judge clear 78.1%, about what the evidence score clears at matched retention (76.0%) and less than the any-of-three rule (81.9%). The networks are what lifts the rule above the scores: with the starter as judge no radius reaches 80% cleared while keeping 95% ([control.py](control.py), [control.json](control.json), run after the sealed test).

## Limits

- **The radius was chosen on the pilot and the result depends on it.** On the sealed blocks: 92.7% kept and 98.8% cleared at 2.0 px, which would have missed the bar; 96.8% and 96.5% at 2.25 px; 98.8% and 91.5% at 2.5 px; 99.8% and 76.9% at 3.0 px. A first attempt at 1 px kept 30% of real losses on the pilot, because a raw peak lies a median 0.94 px from the ensemble's detection.
- **Eighth use of the sealed blocks.** Earlier scores had been seen on these same candidates.
- **Second series, no rule.** On the five test frames of the Vasudevan stack the rule kept 184 of 194 real losses (94.8%) and cleared 129 of 132 spurious ones (97.7%). The kept share is just under 95%.
- One raised cutoff (0.55), bulk SrTiO₃ only. Not tested on the ten experimental frames or the Wei images, which have no repeated-scan truth.

## Files

- [PROTOCOL.md](PROTOCOL.md), [protocol.lock.json](protocol.lock.json): the plan with its forecast, and its hashes.
- [judge118.py](judge118.py): pilot and sealed run. [pilot.json](pilot.json), [pilot_rows.json](pilot_rows.json), `rows.json`.
- [tally.py](tally.py), [results.json](results.json): scoring.
- [matched.py](matched.py), [matched.json](matched.json): the scores at matched retention, run afterwards.
- [verify.py](verify.py): rebuilds every number from the stored rows with NumPy (under a minute).

```
python -E -B studies/judge-118/verify.py
```

No deviations from the protocol.
