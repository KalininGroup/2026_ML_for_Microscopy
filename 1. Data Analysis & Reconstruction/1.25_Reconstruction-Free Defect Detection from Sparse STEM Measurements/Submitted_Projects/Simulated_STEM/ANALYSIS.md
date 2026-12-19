# Which defects would you inspect?

An analyst has measurements from one fifth of the pixels in a simulated scanning transmission electron microscopy (STEM) image. Should the software estimate the missing pixels before ranking possible defects?

**On 21 previously studied tungsten diselenide (WSe₂) simulations, direct detection saved 19.14 ms of processing per field over local filling with similar pooled detection scores.** Fourier filling gave the smallest average position error among the sites it found. Under added noise, neither direct detection nor local filling could meet both goals at any tested fraction. We wanted nine in ten calls to be correct and three in four annotated sites to be found.

The [paper](docs/Sparse-STEM-paper.pdf) reports an archived comparison of three convolutional neural networks (CNNs). The [runnable example](#inspect-one-hit-and-one-false-call) uses a separate physical model. Both studies use simulations.

## Why the noisy list falls short

A call is a predicted coordinate. A hit pairs one call with one annotation within three native pixels. We first maximize the number of pairs, then minimize their total distance. Two calls near one annotation can earn at most one hit for that annotation. Unmatched calls count as false calls and unmatched annotations as misses.

At 20% sampling, we scored the direct CNN against the same 3,133 annotations twice. The [native](study/science/data/cnn/emseek.csv#L18) and [noisy](study/science/data/cnn/emseek.csv#L28) views therefore contribute 6,266 [pooled appearances](study/science/data/cnn/emseek.csv#L8).

| View | Calls | Hits | False calls | Misses | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Native | 2,839 | 2,639 | 200 | 494 | 92.96% | 84.23% |
| Added noise | 2,818 | 2,527 | 291 | 606 | 89.67% | 80.66% |
| Pooled | 5,657 | 5,166 | 491 | 1,100 | 91.32% | 82.44% |

The noisy list was only 21 calls shorter, yet it contained 91 more false calls. Its 2,527 hits account for **89.67% of the 2,818 calls** (precision) and **80.66% of the 3,133 annotations** (recall). To reach 90% precision while keeping all 2,527 hits, we would need to remove at least 11 false calls. Raising the score cutoff can also discard real matches.

That cost appeared in a [separate cutoff check](study/science/data/monitor/summary.csv#L135-L147). On 17 reused monitoring images with noise, a stricter rule removed 64 false calls and lost 112 hits. Precision rose from 88.7% to 90.7% while recall fell from 81.4% to 77.0%. These images had already helped select the model. The stricter rule remains unverified on fresh images.

## From measured pixels to coordinates

All three pipelines received the same 209,715 readings per 1,024 × 1,024 field at 20%. Within each 128-row strip the mask sampled every fifth pixel, shifting by two per row. Each strip had its own phase, followed by a final adjustment to the exact count. The noisy copy reused those addresses and added Gaussian noise with standard deviation equal to 25% of the native sampled intensity standard deviation.

Each pipeline standardizes intensities using measured pixels alone. A reading equal to the sample mean becomes zero. The direct detector also stores zero in every gap. A second grid, the **mask**, gives the detector a way to distinguish a measured mean `(0, 1)` from a skipped location `(0, 0)`.

| Input to the detector | What goes in a gap? |
|---|---|
| Direct | Standardized zero. |
| Local fill | A weighted mean of observed neighbors in a 5 × 5 window, using weights 1, 4, 6, 4, 1 along each axis. An empty window gives zero. |
| Fourier fill | An estimate of the repeating lattice from a training-derived power spectrum, with locally smoothed residuals. |

Both filling methods restore measured values and [keep the mask](docs/pipelines.png). Each CNN packs a 4 × 4 cell into 32 channels, one for each of 16 intensities and 16 mask bits. A convolution and two residual blocks feed a prediction head that returns one score and two offsets from the cell center. Ranked local maxima meeting the cutoff yield up to 150 coordinates per view. Scores prioritize inspection without identifying chemical species.

Each network had 47,555 trainable parameters and its own fitted weights. Training combined focal loss for detection with smooth L1 loss for the offsets. The [training record](study/CNN-METHOD.md) documents 24 epochs for direct and local detection. The comparison measures the complete fitted pipelines. It cannot isolate the effect of changing the input to a single fixed network.

### How the cutoff was chosen

We used [EMSeek’s 107 simulated WSe₂ fields](study/ATTRIBUTION.md) in groups. We fitted the networks on IDs 1–48, selected checkpoints on 49–65 and calibrated cutoffs on 66–74. We excluded IDs 75–86 because of [earlier uses](study/science/EMSEEK.md). Assessment reused IDs 87–107. Different identifiers can share simulation ancestry, and this panel had no independent intact controls.

For each method and sampling fraction, calibration kept tied scores together and chose the lowest cutoff yielding at least 30 hits and **91.5% precision** across both calibration views. We then froze the cutoff. Our assessment targets were **90% precision and 75% recall**, with a separate warm processing target below 100 ms. These were [project choices](study/CHALLENGE.md).

## What did filling change at 20%?

| [Pooled pipeline](paper/comparison.csv) | Hits | False calls | Misses | F1 | Mean error on matches | Median time |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 5,166 | 491 | 1,100 | 0.8666 | 0.581 px | 52.34 ms |
| Local fill | 5,149 | 516 | 1,117 | 0.8631 | 0.577 px | 71.48 ms |
| Fourier fill | 5,106 | 506 | 1,160 | 0.8597 | 0.526 px | 107.28 ms |

### Similar detection scores

Direct detection made 17 more matches across the two views and 25 fewer false calls than local filling. F1 combines precision and recall as twice the hits divided by the sum of calls and target appearances. The difference between 10,332/11,923 and 10,298/11,931 is **+0.34 percentage points** before rounding the individual scores.

The [paired 95% interval](study/science/data/cnn/effects.csv#L35) of −0.04 to +0.73 points includes zero and lies within our ±1-point tolerance. We resampled 21 whole fields with replacement 10,000 times, keeping both views and all methods together. The interval describes sensitivity to reweighting these fields. It leaves the direction of the F1 difference uncertain.

### Smaller errors on a different set of sites

Fourier filling averaged [0.055 pixels less error](study/science/data/cnn/effects.csv#L33) than direct detection, but its average covered 60 fewer matches. A difficult site can disappear from the average when a detector misses it. To decide whether Fourier filling moves the *same* sites closer to their annotations, we would need distances on common matches.

### Where the time went

The [warm wall times](study/science/data/cnn/timing.csv#L18-L21) on one CPU thread include normalization, filling where used, inference and selection. Preparation alone took 3.27 ms for direct detection and 21.89 ms for local filling. Overall, direct processing took 26.8% less time than local filling. Fourier took 2.05 times as long as direct detection and exceeded 100 ms.

The 19.14 ms saving is a difference of medians. The archive has no confidence interval for that difference or noise-specific timings. The clock excluded mask generation, scanning, file access, transfer, matching and human review. Scan time and electron dose savings remain untested.

### Why 20% is only the first passing setting

At 17.5%, pooled direct recall reached 73.7%. At 20% both direct and local detection first passed both pooled accuracy targets on the [five-setting grid](study/CNN-METHOD.md#all-five-tested-settings). Moving from 20% to 25% gave the [noisy direct detector](study/science/data/cnn/emseek.csv#L28-L30) 205 more hits and 73 more false calls, lowering precision to 88.2%. The mask and cutoff also changed. The [curves](study/science/figures/sampling.png) cannot identify a minimum sampling fraction.

## Can a different cutoff rescue a new camera?

A second simulation changed the camera response, geometry and labels together. The noisy test used 80 fields containing 11,920 targets and 80 intact fields. A false call counts one unmatched coordinate anywhere. An intact-field alert counts a field once, however many calls it contains.

| [Original cutoffs at 20%](study/science/data/transfer/summary.csv#L4-L5) | Hits | Misses | False calls | Recall | Intact fields flagged |
|---|---:|---:|---:|---:|---:|
| Direct | 2,570 | 9,350 | 2,955 | 21.6% | 50/80 |
| Local fill | 3,439 | 8,481 | 6,114 | 28.9% | 59/80 |

Local filling recovered 869 more targets at the cost of 3,159 additional false calls. Even inspecting [all 150 candidates per field](study/science/data/transfer/summary.csv#L22-L23) recovered only 34.3% for direct and 44.1% for local filling. **No cutoff on those lists can reach 75% recall.** A shorter list cannot contain more one-to-one matches than the full list.

### When the candidate sites are already known

A [separate simulation](follow-up/summary.csv#L8-L15) gave two new networks 64 candidate positions, 45 readings per position and at most one inspection. After a change in imaging conditions, both original cutoffs flagged 52 of 1,024 intact test fields. Calibrating on 1,024 separate intact fields reduced this to 30 for direct and 26 for completion. The one-sided 95% upper bounds on the alert probability fell from 6.36% to 3.95% and 3.51%, respectively, meeting the 5% criterion for each rule.

That protection cost correct identifications. On 1,024 single-defect fields, direct fell from 954 to 914 and completion from 958 to 916. Completion led the five controls. Direct recall trailed it by 0.20 percentage points. The [95% interval](follow-up/decision.json) for direct minus the best control was −1.27 to +0.78 points, [reselecting the control](follow-up/train_eval.py#L801-L817) in each paired resample. The 30/1,024 alert result depends on supplied sites and local calibration. The field-wide search still flagged 50/80 intact fields.

## Inspect one hit and one false call

The [physical lattice reader](study/example/README.md) runs on a drawing with 97 deliberately dimmed sites. Its [first direct prediction](study/example/expected.json#L18-L22) at (296.081, 425.631) lies 0.146 pixels from the [planted center](study/example/targets.csv#L26) at (296.201, 425.716). [Rank 98](study/example/expected.json#L503-L507) at (55.253, 552.908) misses its [nearest target](study/example/targets.csv#L6) by 42.251 pixels. Both physical readers found all 97 planted sites. Direct added two false calls and periodic completion added one.

On the [21 EMSeek originals](study/science/data/emseek/summary.csv#L114-L115), those physical readers recovered just 28.6% and 19.1% of appearances at 20%. Given exactly [40 inspections per view](study/science/data/emseek/summary.csv#L144-L145), each recovered 1,570 of 6,266. An empty list cannot rule out defects.

From the repository root, `python3 -IBS study/example/verify.py` checks the saved physical coordinates. [Run the physical reader](README.md#run-the-physical-reader) to generate them again. For the archived CNNs, `python3 -IBS check_results.py` checks the [summary arithmetic](paper/METHOD.md) and recorded contrasts. The archive omits the EMSeek images and labels, field-wide CNN fitting and inference code, weights and per-field predictions. It cannot regenerate those fits, timings or bootstrap draws.

## Before relying on a shortlist

Test known defects and intact fields from the intended setup, keeping calibration and assessment specimens separate. Fix the inspection budget and report missed sites and intact-field alerts alongside precision. If the full candidate list misses the recall target, revisit how candidates are generated before adjusting the cutoff. If coordinates matter, compare distances on shared matches. A useful next experiment would refine only flagged neighborhoods while hiding future scan rows, then compare with random neighborhoods, direct detection and full reconstruction at equal acquisition and review cost.
