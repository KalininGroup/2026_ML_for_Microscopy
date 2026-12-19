# A denoising ensemble with a member vote, and a two-part reliability score

Rohitdutt Pujari · challenge 1.18 · [Protocol](PROTOCOL.md), hashed before any held-out frame was scored for these outcomes

**Both registered rules were met.** On 85 single frames of SrTiO₃ scored against the mean of 20 other frames, a five-network ensemble with a vote between its members measured 97.3% of the lattice spacings against 90.6% for the starter's Gaussian smoothing. The error of the measured spacings fell from 0.75 to 0.53 px (11.7 to 8.3 pm) and spurious detections fell from 947 to 391. A reliability score that needs no training ranked the spacings 6.9% better than the evidence score.

![A test frame under the three detectors, spacing error, and error against coverage](figure.png)

The images show one test frame of the second series. The numbers are from the 85 held-out frames of the first series, whose images are not stored here.

## The detector

Five small U-Nets are trained on the 10,000 procedural images of the [ParticleLocSeg record](https://doi.org/10.5281/zenodo.10887716), noisy image in and clean column map out. Each sees its own 90% of the scenes. No network saw a frame of the test series.

The starter's own finder then runs on the mean of the five output maps at the starter's cutoff of 0.25. A detection is kept only if every member shows a peak within 2 px of at least 0.9 on that member's own scale. The cutoff and the vote were fixed on blocks 1 and 2 of the series.

Truth is the registered mean of 20 frames of the same field ([repeat-118](../repeat-118/README.md)). A lattice spacing is a pair of nearest-neighbour columns of that mean. It is measured when both columns are found.

| Zhang, blocks 3 to 19 | Columns found | Spurious | Position error, px | Spacings measured | Spacing error, px |
|---|---:|---:|---:|---:|---:|
| Raw | 22,111 (80.8%) | 7,718 | 1.070 | 30,494 (65.5%) | 0.938 |
| Starter's smoothing | 26,012 (95.1%) | 947 | 0.879 | 42,156 (90.6%) | 0.751 |
| **Ensemble with vote** | **26,942 (98.5%)** | **391** | **0.667** | **45,278 (97.3%)** | **0.528** |
| Mean map at cutoff 1.0, no vote | 26,951 (98.5%) | 719 | 0.667 | 45,315 (97.3%) | 0.528 |
| One network at cutoff 1.0, no vote | 26,724 (97.7%) | 1,075 | 0.662 | 44,556 (95.7%) | 0.520 |

27,355 columns and 46,550 lattice spacings in 85 test frames. One pixel is 15.6 pm. Detections at the edge or near an unconfirmed node are left out of both counts: 8,431 for the starter and 5,592 for the ensemble.

| Criterion, ensemble minus starter | Result | Met |
|---|---|---|
| At least 3.0 points more spacings, lower limit above zero | +6.7 points (5.7 to 7.8) | Yes |
| Upper limit of the spacing-error difference at most zero | −0.223 px (−0.229 to −0.216) | Yes |
| Upper limit of the spurious-detection difference at most zero | −556 (−688 to −420) | Yes |

Intervals are from 10,000 resamples of the 17 blocks. Each of the 17 blocks shows more spacings, lower error and fewer spurious detections.

**The vote is what keeps false columns out.** The two controls use no vote and a higher cutoff of 1.0. The mean map then reaches the same 97.3% with 719 spurious detections. One network has 1,075, more than the starter's 947, and would have missed the third criterion. Agreement between members is the uncertainty estimate here. Against the mean-map control it leaves 328 fewer spurious detections and 37 fewer spacings.

On the second series, five frames from Vasudevan and Duscher, the ensemble measured 6,477 of 6,485 spacings against 6,301, with 10 spurious detections against 28 and an error of 0.40 against 0.62 px. The starter already measures 97.2% there, so the gain is 2.7 points.

## The reliability score

The score ranks the spacings that stay measurable after the starter's smoothing, the population of [ranking-118](../ranking-118/README.md) row for row. The loss is the error against the 20-frame mean, capped at 2 px. A false spacing takes 2 px.

**Filter-bank spread.** The raw frame is filtered at five Gaussian widths from 0.75 to 2 px and the spacing is measured in each. A spacing whose length moves with the filter width is less trustworthy. The combined score adds the rank of this spread to the rank of the evidence score, both taken against frozen development tables. Nothing is trained.

| Score | Area under error against coverage, px | Share of the possible gain |
|---|---:|---:|
| No ranking | 1.121 | 0 |
| Starter confidence | 0.922 | 0.34 |
| Cutoff margin | 0.888 | 0.40 |
| Evidence score | 0.852 | 0.46 |
| **Combined score** | **0.793** | **0.57** |
| Perfect ranking | 0.543 | 1 |
| Filter-bank spread alone | 0.869 | 0.44 |
| Ensemble peak height | 0.852 | 0.47 |
| Spread between ensemble members | 0.893 | 0.39 |

4,558 measurable spacings, 1,083 of them false. The combined score is 0.059 px below the evidence score (0.042 to 0.074), which is 6.9% against a registered bar of 5%. It is lower in 15 of the 17 blocks. On the second series it is 0.529 against 0.634 on 250 spacings.

Three things qualify this result.

- **The gain is not the network's.** Scores read from the ensemble tie the evidence score (0.852) or fall below it. The combined score uses Gaussian filters only.
- **The gain is in ordering real spacings by error.** On real spacings alone the combined score recovers 0.33 of the possible gain (0.30 to 0.36) against 0.10 for the evidence score. It does not flag false spacings better: the area under the ROC curve for "false, or error above 1.5 px" is 0.858 against 0.859. Between about 60% and 80% coverage its curve lies above the evidence score's.
- **The score is calibrated in order, not in value.** From the lowest fifth of the score to the highest, the share of false spacings is 81%, 20%, 13%, 5% and 0%, and the mean error of real ones falls from 1.39 to 0.64 px.

## Other cohorts, run after the registered test

No rule was set for these. Columns are matched and spacings counted as in [method-118](../method-118/README.md). The experimental rows are agreement with fitted references. The ten frames come from the record whose synthetic images trained the networks, so their row is not an independent test of accuracy.

| Cohort | Arm | Spacings measured | Extra detections | Missing columns | F1 | Spacing error, px |
|---|---|---:|---:|---:|---:|---:|
| Ten experimental frames, 514 spacings | Starter | 455 (88.5%) | 51 | 51 | 0.927 | 0.225 |
| | Cutoff rule | 474 (92.2%) | 51 | 36 | 0.939 | 0.227 |
| | **Ensemble with vote** | **508 (98.8%)** | **30** | **5** | **0.976** | **0.124** |
| Procedural test scenes, 4,848 images, 212,064 spacings | Starter | 185,249 (87.4%) | 2,995 | 22,454 | 0.956 | 0.409 |
| | Cutoff rule | 188,323 (88.8%) | 5,113 | 18,671 | 0.959 | 0.414 |
| | **Ensemble with vote** | **201,174 (94.9%)** | **211** | **10,007** | **0.983** | **0.206** |
| Wei, 94 images, 27,804 spacings | Starter | 17,947 (64.5%) | 38,627 | 9,664 | 0.583 | 0.633 |
| | Cutoff rule | 17,948 (64.6%) | 38,628 | 9,663 | 0.583 | 0.633 |
| | Ensemble with vote | 13,852 (49.8%) | 10,563 | 18,064 | 0.639 | 0.416 |

On the ten frames the ensemble measures more spacings than the starter in all ten, and on the 455 spacings both measure its error is 0.112 px against 0.225. The procedural test scenes come from the ladder file of the record. The networks were trained on another file, and no training scene repeats one of these.

**The ensemble does not help on the Wei images.** It measures 4,095 fewer spacings than the starter there. It also makes 28,064 fewer extra detections, so F1 is higher, but a user who needs coverage on those images loses it.

**Where it fails.** The networks were trained on images whose median column spacing lies between 8.1 and 14.3 px (5th to 95th percentile, median 11.2). The ten experimental frames lie inside that range and 65 of the 94 Wei images do not ([wei.py](wei.py), [wei.json](wei.json), run afterwards, no rule):

| Wei images by reference column spacing | Images | Spacings | Starter | Ensemble, vote off | Ensemble with vote |
|---|---:|---:|---:|---:|---:|
| Below the training range | 4 | 1,570 | 29.1% | 70.8% | 54.9% |
| Inside the training range | 29 | 8,420 | 85.9% | 91.7% | 82.8% |
| Above the training range | 61 | 17,814 | 57.6% | 43.4% | 33.8% |

Two things cost coverage. On the 61 images with wider spacing the mean map loses spacings before any vote (43.4% against the starter's 57.6%). The vote then costs 6 to 16 points in every group; inside the training range it turns a lead over the starter into a small deficit. Spacing is not the whole explanation: the repeated-scan frames have a spacing of about 18 px and the ensemble does well on them.

Resampling an image to the training spacing did not repair this ([rescale.py](rescale.py), [rescale.json](rescale.json), run afterwards, no rule). The spacing was estimated without labels from the starter's own detections, which was within 10% of the reference spacing in 56 of the 94 images. With that estimate 51 images were resampled. Coverage rose from 49.8% to 57.3%, still below the starter's 64.5%, and extra detections rose from 10,563 to 35,576. Resampling with a better estimate of the spacing was not tried.

## What was tried and dropped

A blind-spot network (Noise2Void) trained on frames 25 to 74 of the series itself was tried on the development blocks first. With the mean map and no vote it found 87.4% of columns and 77.5% of spacings with an error of 0.84 px, worse than the starter on all three, and its scores ranked worse than the evidence score (0.814 against 0.738). The resampled frames carry correlated noise, which a blind-spot loss can learn to copy. It was not run on the held-out blocks. [`dev_rows-blindspot.json`](dev_rows-blindspot.json) holds its development rows under the registered vote, where it keeps 31% of columns.

One of the five supervised networks failed to train. Its final training loss was 90 times the median. A rule that reads only the training log replaced it with the next seed before any held-out frame was scored. [`train-synthetic.log`](train-synthetic.log) records both.

## Limits

- Blocks 3 to 19 were not blind. Earlier studies had scored the starter on them three times. No network output and no filter-bank spread had been computed on them before the lock.
- The registered test covers two series of bulk SrTiO₃. The ten frames and the procedural scenes were run afterwards, without a rule.
- The networks are trained on procedural images of particles. On the Wei images the detector loses coverage. A new kind of sample needs its own check before the detector is trusted.
- A network trained to return columns can return columns that are not there. The vote reduces this and does not remove it: 391 spurious detections remain in 85 frames.
- The truth is the mean of 20 noisy frames. Scan distortion in a single frame counts as error for every arm.
- The settings were chosen on two development blocks from several candidates. [`tune.json`](tune.json) and [`dev_rows-synthetic.json`](dev_rows-synthetic.json) hold what was seen.

## Use the detector

```
python -E -B detect.py image.npy columns.csv
```

This needs PyTorch and runs on a CPU if there is no GPU. It writes each column with its mean peak height and the lowest height among the five members. The lowest height is what the vote reads.

## Check the results

```
python -E -B verify.py
```

This checks the hashes and rebuilds every table, interval and verdict from the saved rows with NumPy and SciPy. The 10,000 resamples take a few minutes.

To repeat the whole study you need PyTorch with a GPU, the ParticleLocSeg training file exported by `export.py` to the folder named in `METHOD118`, and the two series in the folders named in `ZHANG118` and `VASUDEVAN118` ([repeat-118](../repeat-118/README.md) lists the sources).

```
python -E -B train.py synthetic      # five members, about 30 minutes on a laptop GPU
python -E -B repair.py synthetic     # replaces a member that failed to train
python -E -B dev.py synthetic        # development blocks 1 and 2
python -E -B tune.py                 # cutoff and vote on the development blocks
python -E -B run.py                  # held-out blocks, once
python -E -B analyze.py              # tables, intervals, verdict
python -E -B posthoc.py              # the other cohorts
python -E -B figure.py
```

| File | Holds |
|---|---|
| `protocol.lock.json` | Hashes of the protocol, code, weights and development outputs, taken before the held-out run |
| `weights-synthetic.pt` | The five networks used |
| `choice.json` | The detector settings and the frozen development tables of the combined score |
| `rows.json`, `results.json` | Every scored spacing and frame, and the analysis |
| `perblock.json`, `posthoc.json` | Per-block view and the other cohorts, both made after the registered run |
| `detect.py` | The detector as one function and a command |
| `weights-synthetic.first.pt`, `weights-blindspot.pt` | The ensemble before the repair, and the dropped blind-spot networks |
