# Protocol: a denoising ensemble and a two-part reliability score, tested on repeated scans

Rohitdutt Pujari · challenge 1.18 · hashed in `protocol.lock.json` before the held-out blocks were scored for these outcomes

## Questions

1. **Detector.** Does a small ensemble of denoising networks, with a vote between its members, let the starter's fixed finder measure more lattice spacings on single frames than the starter's Gaussian smoothing, without more spurious detections and without higher spacing error?
2. **Reliability.** Does a score that combines the evidence score with the spread of a spacing across filter widths rank the spacings that stay measurable after the starter's smoothing better than the evidence score alone?

## Data and truth

Truth, registration, lattice, labels and gates are those of `repeat-118` and `ranking-118`, imported without change. Zhang et al., 500 HAADF frames of SrTiO₃ in blocks of 25. In each block five frames are test frames and the registered mean of the other 20 gives the columns. Blocks 3 to 19 are held out. The Vasudevan and Duscher stack is one more block.

## What has already been seen

- Blocks 1 and 2 (frames 25 to 74) are the development data. Every setting below was fixed on them. `dev_rows-synthetic.json` and `tune.json` hold what was seen.
- Blocks 3 to 19 are not blind. They were scored in `repeat-118`, its stress test and `ranking-118`, and this is their fourth use. Their images, the starter's detections and the evidence score on them are known. No network output, no filter-bank spread and no detection of the ensemble has been computed on them.
- No network was trained on any frame of blocks 3 to 19 or of the Vasudevan stack. Their reference frames define the truth, so training on them would leak it.

## The ensemble

Five networks of one small U-Net design (24, 48 and 96 channels). Each is trained on its own 90% of the 10,000 procedural images of the ParticleLocSeg training file, noisy image in and clean column map out, 4,000 steps, seeds 118001 to 118005. Those images were scored once in `method-118`. They are used here for training only. A member whose final training loss is more than ten times the median of the five failed to train and is retrained with the next seed. This happened once (seed 118004, replaced by 118006). The rule reads the training log and no test image. `train-synthetic.log` records it.

A second way of training was tried on the development blocks and dropped: a blind-spot network (Noise2Void) trained on frames 25 to 74 alone. Its detections and its scores were worse than the starter's on those blocks, probably because the resampled frames carry correlated noise. It is not run on the held-out blocks.

## Detector

The frame is scaled as the starter scales it and passed through the five members. The fixed finder runs on the mean of the member maps, with no further filter, at the starter's cutoff of 0.25. A detection is kept only if every member shows a peak within 2 px of at least 0.9 on that member's own scale, where 0 is the median of its map and 1 its 99th percentile. Both numbers were fixed on blocks 1 and 2.

Scoring is at the level of columns. A detection is real, spurious or excluded by the labels of `repeat-118`. A lattice spacing is a pair of nearest-neighbour columns of the 20-frame mean, both inside the margin. It is measured when both columns are found, and its error is the absolute difference between the detected length and the length in the mean.

**Rule.** The ensemble detector beats the starter's smoothing if, on Zhang blocks 3 to 19 pooled,

- it measures at least 3.0 points more of the lattice spacings, with the lower limit above zero,
- the upper limit of the difference in mean spacing error is at most zero, and
- the upper limit of the difference in the number of spurious detections is at most zero.

On the development blocks the differences were +6.0 points, −0.20 px and −32 detections.

Two controls are reported without a rule: the mean map at a cutoff of 1.0 with no vote, and a single member at 1.0. They show what the vote adds.

## Reliability score

The population is that of `ranking-118`, row for row: raw nearest-neighbour spacings of the test frames that are still measurable after the starter's smoothing. The loss is the error against the 20-frame mean, capped at 2 px, and a false spacing takes 2 px.

- **Filter-bank spread.** The scaled raw frame is filtered with Gaussians of 0.75, 1, 1.25, 1.5 and 2 px. In each, the peak near each raw endpoint is located and the spacing is measured. The score is minus the standard deviation of the five spacings. It needs no training.
- **Combined score (primary).** The position of the filter-bank spread in its development distribution plus the position of the evidence score in its development distribution. The two tables are frozen in `choice.json`.

It was chosen on the development blocks, where its summary was 0.671 px against 0.738 for the evidence score. Combinations with network scores were within 0.005 px of it, and the simplest was taken. Scores read from the ensemble (peak height, spread between members) are reported beside it.

**Rule.** The combined score beats the evidence score if its area under the error-against-coverage curve (AURC) is lower by at least 5% of the evidence score's AURC and the 95% interval of the paired difference excludes zero.

## Reported without a rule

- The same comparison against the cutoff margin and the lower endpoint confidence.
- Real spacings only, where the loss is the error itself. The combined score is said to rank precision if its gain is at least 0.10 with a lower limit above zero.
- Caps of 1 and 3 px. A binary form (false, or error above 1.5 px).
- Calibration: fifths of the combined score with the share of false spacings and the mean error of real ones.
- The Vasudevan block, both questions, counts only.

## Statistics and conduct

Intervals are 95% percentile intervals from 10,000 resamples of blocks, seed 118. If fewer than 10 of blocks 3 to 19 pass the gates of `repeat-118` the study is not testable.

One run. `run.py` refuses to run twice. No retraining, no change of settings and no change of rule after the lock. A miss is reported as a miss. The gains on two development blocks may not hold on 17: the settings were chosen from several candidates on little data.

## Limits known in advance

- Bulk SrTiO₃, two series, one field of view each. The networks were trained on procedural images of particles and may not transfer to other samples.
- A network trained to return columns can also return columns that are not there. The spurious count measures this on a perfect crystal only.
- The truth is the mean of noisy frames. Scan distortion in a single frame counts as error.
