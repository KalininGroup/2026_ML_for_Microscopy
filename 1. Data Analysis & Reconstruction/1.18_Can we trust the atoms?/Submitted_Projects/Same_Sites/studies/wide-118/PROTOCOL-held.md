# Protocol: the retrained ensemble on the held-out repeated scans

Rohitdutt Pujari, challenge 1.18. Written and hashed before the retrained networks were applied to any frame of Zhang blocks 3 to 19 or of the Vasudevan stack. The first [protocol](PROTOCOL.md) of this folder and its files are unchanged.

## Why

There are now two sets of weights. The first holds the registered result on held-out repeated scans ([ensemble-118](../ensemble-118/README.md)). The retrained set removed most of the first set's loss on the Wei images but has been run on repeated scans only for the two development blocks. This test asks whether the retrained weights also pass the original criteria on the held-out blocks, so that one set of weights can serve as the detector.

## What has already been seen

- All results of ensemble-118 on these blocks, per block: the starter's and the first ensemble's coverage, error and spurious detections. **This is the seventh use of Zhang blocks 3 to 19.**
- The retrained weights on development blocks 1 and 2: 98.4% of 5,105 lattice spacings against 96.7% for the first weights and 90.8% for the starter, with 7, 72 and 104 spurious detections ([dev.json](dev.json)).
- All results of the first protocol of this folder: the Wei images and the ten experimental frames.
- The retrained weights have not been applied to any held-out frame. Nothing is chosen here: weights, finder, cutoff of 0.25 and vote of 0.9 are fixed.

**Forecast.** Both rules are expected to be met.

## Test

The 85 test frames of Zhang blocks 3 to 19, with the consensus columns, matching and lattice spacings of ensemble-118, computed by its code. The run asserts that the starter and the first ensemble reproduce the stored tables of ensemble-118 frame for frame. Intervals are 95%, from 10,000 resamples of the 17 blocks (seed 118).

**Rule H1, retrained ensemble against the starter's smoothing: the three criteria of ensemble-118, unchanged.** At least 3.0 points more of the lattice spacings measured with the lower limit above zero; spacing error not higher (upper limit of the difference at or below zero); spurious detections not more (upper limit at or below zero).

**Rule H2, retrained against first ensemble: not worse.** Lower limit of the difference in spacings measured at or above −1.0 point; upper limit of the difference in spacing error at or below +0.02 px; upper limit of the difference in spurious detections at or below zero.

Reported without a rule: the count of blocks in which the retrained ensemble has more spacings, lower error and no more spurious detections than the starter; the retrained ensemble with the vote off; the five test frames of the Vasudevan stack (one block, no interval).

## What is claimed

If H1 and H2 are both met, the retrained weights pass the registered detector test and are not worse than the first weights on these scans, and they may be named as the detector. If H1 is met and H2 is not, they beat the starter but the first weights stay the detector for repeated scans. If H1 is missed, the first weights stay the detector. The reliability score of ensemble-118 was built on the first weights' development tables and is not retested here.

## Run

`held.py` once (it refuses to overwrite its output), then `held_tally.py`. Deviations are listed in the README.
