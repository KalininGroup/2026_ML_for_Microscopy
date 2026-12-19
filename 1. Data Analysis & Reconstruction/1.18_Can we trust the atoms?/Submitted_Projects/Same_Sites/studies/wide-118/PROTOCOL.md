# Protocol: the ensemble retrained over a wider range of column spacings, on the Wei images

Rohitdutt Pujari, challenge 1.18. Written and hashed after the networks were trained and before they were applied to any Wei image or to the ten experimental frames. The files of [ensemble-118](../ensemble-118/PROTOCOL.md) are unchanged and are imported as they are.

## Why

The ensemble of ensemble-118 measured fewer spacings than the starter on the 94 Wei images (49.8% against 64.5%). A look at those results per image, made afterwards, showed that the training images have a median column spacing of 8.1 to 14.3 px and that the loss grows with spacing: above 22 px the ensemble measured 12.7% and 0.6% of the spacings in two bands where the starter measured 48.6% and 19.5% ([wei.json](../ensemble-118/wei.json)). Resampling the test image did not repair it. This study changes the training data instead.

## What has already been seen

- Everything in the protocol of ensemble-118 and all its results, including the per-image results on the Wei images named above. **The Wei images are therefore not an untouched test set: the idea tested here came from them.** What is new is that the retrained networks have never been applied to them, and nothing is chosen on them.
- The training log of the new networks ([train-wide.log](train-wide.log)) and their result on Zhang blocks 1 and 2, the development blocks ([dev.json](dev.json)): on the 10 test frames of those blocks the new weights measured 98.4% of 5,105 lattice spacings against 96.7% for the old weights and 90.8% for the starter, with spacing error 0.400, 0.498 and 0.696 px and 7, 72 and 104 spurious detections. So resampling the training scenes did not hurt on the repeated scans, whose spacing is about 18 px. All five members trained (final losses 0.00061 to 0.00079); none was replaced.
- The vote also costs coverage on the Wei images (6 to 16 points in every spacing band with the old weights). Retraining does not address that.

**Forecast.** Rule 1 is expected to be met: the old weights find almost nothing above 22 px. Rule 2 is expected to be missed: inside the training range the old ensemble with its vote is already 3 points below the starter, so parity is the likely ceiling.

## What changes

Only the training images. Each of the 10,000 procedural scenes of ensemble-118 is resampled once by a factor drawn log-uniformly from 0.7 to 3.2 (bilinear), then cut or reflect-padded back to 128 px. Bilinear resampling smooths pixel noise, so white noise is added to return the image's high-frequency level to its value before resampling. The targets are resampled the same way. Network, loss, optimiser, 4,000 steps, five members (seeds 118101 to 118105), the rule for replacing a member that fails to train, the finder, its cutoff of 0.25 and the member vote of 0.9 are those of ensemble-118. Nothing was tuned; the factor range was set from the spacings in `wei.json` and the network's receptive field (about 44 px).

## Test

All 94 Wei images, scored as in method-118 and the post hoc table of ensemble-118: reference columns matched within 2 px, a reference nearest-neighbour spacing measured when both columns are matched. References are fitted, so every figure is agreement. Intervals are 95%, from 10,000 resamples of the images (seed 118).

**Rule 1, the effect of retraining: new weights against old weights, same detector settings.** Met if all three hold:

- at least 3.0 points more of the reference spacings measured, with the lower limit above zero,
- mean spacing error not higher (upper limit of the difference at or below zero),
- F1 of column detection not lower (lower limit of the difference at or above zero).

F1 stands here in place of the count of extra detections used in ensemble-118, because the old weights detect almost nothing in many of these images and any detector that finds columns there will also add detections.

**Rule 2, against the starter's smoothing, the three criteria of ensemble-118 unchanged:** at least 3.0 points more spacings with the lower limit above zero, spacing error not higher, and extra detections not more.

Reported without a rule: each arm with the vote switched off, results by spacing band, and the same table on the ten experimental frames.

## What is claimed

If rule 1 is met, the loss at wide spacing was a property of the training images. Only if rule 2 is also met does the retrained ensemble beat the starter on these images. In no case do the new weights replace the detector of ensemble-118: its registered result on repeated scans belongs to the old weights, and the new ones have been checked there only on the two development blocks.

## Run

`wide118.py run` once (it refuses to overwrite its output), then `tally.py`. Deviations are listed in the README.
