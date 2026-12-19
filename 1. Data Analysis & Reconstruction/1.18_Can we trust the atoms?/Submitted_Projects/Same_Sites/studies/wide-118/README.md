# The ensemble retrained over a wider range of column spacings

The ensemble of [ensemble-118](../ensemble-118/README.md) measured fewer spacings than the starter on the 94 Wei images, and most of that loss was in images whose columns are further apart than in its training images. Here the same five-member ensemble is trained again on the same 10,000 procedural scenes, each resampled once by a factor between 0.7 and 3.2. Nothing else changes: network, loss, step count, finder, cutoff of 0.25 and member vote of 0.9 are imported from ensemble-118. The [protocol](PROTOCOL.md) was hashed after training and before the new networks saw any Wei image.

The Wei images are not an untouched test set. The idea came from the per-image results of the first ensemble on them. Nothing was chosen on them, and the new networks were applied to them once.

## Result

All figures are agreement with fitted references. Intervals are 95%, from 10,000 resamples of the 94 images.

| On 27,804 reference spacings | Measured | Extra detections | Detection F1 | Spacing error |
|---|---:|---:|---:|---:|
| Starter's smoothing | 64.5% | 38,627 | 0.583 | 0.633 px |
| First ensemble | 49.8% | 10,563 | 0.639 | 0.416 px |
| Retrained ensemble | 67.3% | 2,482 | 0.838 | 0.323 px |

**Rule 1, retrained against first ensemble: met.** 17.4 points more spacings (7.4 to 28.0), spacing error lower by 0.093 px (0.019 to 0.175) and F1 higher by 0.199 (0.114 to 0.290). The loss at wide spacing was a property of the training images.

**Rule 2, retrained against the starter: missed.** It needed 3.0 points more spacings with an interval above zero and got 2.7 (−5.6 to 10.6). The other two criteria were met: spacing error lower by 0.310 px (0.255 to 0.368) and 36,145 fewer extra detections (22,257 to 53,200). The protocol forecast both outcomes.

## By column spacing

Share of reference spacings measured, by the median reference spacing of the image. No rule.

| Spacing | Images | Spacings | Starter | First ensemble | Retrained | Retrained, vote off |
|---|---:|---:|---:|---:|---:|---:|
| Below 8.1 px | 4 | 1,570 | 29.1% | 54.9% | 36.9% | 54.1% |
| 8.1 to 14.3 px | 29 | 8,420 | 85.9% | 82.8% | 75.0% | 85.4% |
| 14.3 to 18 px | 18 | 2,595 | 63.6% | 49.7% | 67.9% | 71.9% |
| 18 to 22 px | 20 | 6,996 | 75.0% | 56.5% | 55.9% | 70.1% |
| 22 to 30 px | 14 | 6,043 | 48.6% | 12.7% | 75.0% | 92.4% |
| Above 30 px | 9 | 2,180 | 19.5% | 0.6% | 73.5% | 89.2% |

Retraining repaired the widest images, where the first ensemble found almost nothing. It cost coverage where the first ensemble was already trained (75.0% against 82.8% at 8.1 to 14.3 px) and did not help at 18 to 22 px.

The member vote is what keeps the retrained ensemble from a clear lead. With the vote off it measured 80.4% of the spacings with 10,905 extra detections, against the starter's 64.5% with 38,627. That arm had no rule, and the vote threshold was fixed on repeated scans, so this is a lead for a later test and not a result.

## Held-out repeated scans, second protocol

The retrained ensemble was then tested once on the 85 held-out frames of Zhang blocks 3 to 19 under a [second protocol](PROTOCOL-held.md), hashed before any held-out frame was scored. Frames, consensus columns, finder, cutoff and vote are those of ensemble-118, and the run checks that the starter and the first ensemble reproduce its stored tables frame for frame. This was the seventh use of those blocks. Intervals are from 10,000 resamples of the 17 blocks.

| On 46,550 lattice spacings | Measured | Spurious detections | Spacing error | Columns found |
|---|---:|---:|---:|---:|
| Starter's smoothing | 90.6% | 947 | 0.751 px | 95.1% |
| First ensemble | 97.3% | 391 | 0.528 px | 98.5% |
| Retrained ensemble | 99.6% | 12 | 0.426 px | 99.7% |

**Rule H1, retrained against the starter, the three criteria of ensemble-118: met.** 9.0 points more spacings (8.2 to 10.0), spacing error lower by 0.325 px (0.319 to 0.331) and 935 fewer spurious detections (785 to 1,091). All three held in each of the 17 blocks; the lowest block measured 98.9%.

**Rule H2, retrained not worse than the first ensemble: met.** The rule allowed up to 1 point fewer spacings. The retrained ensemble measured 2.3 points more (2.0 to 2.6), with error lower by 0.102 px and 379 fewer spurious detections.

Without a rule: with the vote off the retrained ensemble measured 99.7% with 1,201 spurious detections, more than the starter, so the vote is needed. On the five test frames of the second series it measured 6,485 of 6,485 spacings against 6,477 for the first ensemble and 6,301 for the starter, with 16, 10 and 28 spurious detections.

## Where the retrained ensemble is worse

Run after both tests, without a rule ([posthoc.py](posthoc.py), [posthoc.json](posthoc.json)): the 4,848 procedural test scenes that neither ensemble saw in training, whose columns are 8 to 14 px apart.

| On 212,064 reference spacings | Measured | Extra detections | Spacing error |
|---|---:|---:|---:|
| Starter's smoothing | 87.4% | 2,995 | 0.409 px |
| First ensemble | 94.9% | 211 | 0.206 px |
| Retrained ensemble | 85.0% | 188 | 0.222 px |

Training over a wider range cost coverage on closely spaced, noisy columns. The same shows on the Wei images between 8 and 14 px (75.0% against 82.8%).

- **Ten experimental frames, no rule.** 506 of 514 reference spacings against 508 for the first ensemble and 455 for the starter, with 18, 30 and 51 extra detections. Spacing error was 0.142 px against 0.124 px for the first ensemble.

## What is claimed

The first ensemble's loss on wide-spaced images came from its training images, and resampling the training scenes removed it. On held-out repeated scans the retrained ensemble passed the original registered test and was not worse than the first ensemble on any of the three measures. It did not beat the starter's coverage on the Wei images under the registered rule, and it measures fewer spacings than the first ensemble on closely spaced procedural scenes.

So each set of weights is the better one in its own range: the first where columns are about 8 to 14 px apart, the retrained one where they are wider. No rule for choosing between them has been tested. The first protocol said the retrained weights would not replace the detector of ensemble-118; the second protocol tested that question, and the answer is that they do on repeated scans and do not on closely spaced scenes. The reliability score of ensemble-118 was built with the first weights and was not retested.

## Files

- [PROTOCOL.md](PROTOCOL.md), [protocol.lock.json](protocol.lock.json): the first plan and its hashes. [PROTOCOL-held.md](PROTOCOL-held.md), [held.lock.json](held.lock.json): the second.
- [wide118.py](wide118.py): resampling, training, the development check and the single run. [train-wide.log](train-wide.log), `weights-wide.pt`.
- [tally.py](tally.py), [results.json](results.json), `detections.npz`: scoring and its inputs.
- [held.py](held.py), [held_tally.py](held_tally.py), [held_results.json](held_results.json), `held_sites.json`: the held-out run and its scoring.
- [verify.py](verify.py), [held_verify.py](held_verify.py): rebuild every number of the two tests from the stored files with NumPy and SciPy (under a minute each).
- `python studies/ensemble-118/detect.py image.npy columns.csv --wide` runs the detector with the retrained weights.

```
python -E -B studies/wide-118/verify.py
python -E -B studies/wide-118/held_verify.py
```

No deviations from either protocol.
