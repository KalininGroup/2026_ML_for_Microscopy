# What did the same-pixel EMSeek comparison establish?

**The archived networks achieved similar pooled F1 at 20%, with 19.14 ms lower median processing time for direct detection.** On noisy views alone both missed the local precision target. The runnable physical reader has a separate, substantially weaker result on these fields.

## Protocol

The [challenge](../CHALLENGE.md) asks for locations or defect scores, precision, recall, localization error and processing time over predefined sampling fractions, with a reconstruction-first control using the same measurements. We chose the following evaluation convention. The 90% precision, 75% recall, 100 ms warm median, 3 px matching radius, 150-call ceiling and ±1 F1 percentage point equivalence band are local choices.

All 107 WSe₂ PNGs matched 8-bit conversions of [Khan et al.](https://doi.org/10.1038/s41524-023-01042-3) CycleGAN simulations in the [upstream deposit](https://doi.org/10.5281/zenodo.7696721). [EMSeek](https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2) supplies the defect annotations. The linked retrieval revision matches archived image and annotation metadata. The original acquisition commit is unknown. Exact image provenance does not independently validate a label.

The archived networks used original IDs 1–48 for training, 49–65 for monitoring and 66–74 for cutoff selection. IDs 75–86 had other earlier roles. The 21 previously studied assessment originals were IDs 87–107. The field-level grouping is retrospective. A common simulation parent across distinct IDs or related crops cannot be excluded. There is no independent intact control in this panel. Extra noise and alternate masks do not create new specimens.

A 1,024 × 1,024 field uses a fixed repeating pattern with eight independent 128-row strip phases, followed by exact-count correction. Each fraction has its own code. For example, at 20%, measure residues 0, 5, …, 35 of (x + 2y + phase) modulo 40. Use the same measured values in both paths. Unobserved intensities are missing. The native and added-noise variants share positions and labels. The latter adds Gaussian noise with SD 0.25 times the measured intensity SD. [Mask implementation](../core/readers/compare.py)

One-to-one matching counts a hit within 3 native pixels. Precision is hits / calls and recall is hits / targets. F1 is twice the hits divided by calls plus targets. Localization is the mean distance only among matched sites. Pooling combines 6,266 target appearances from 3,133 annotations across the two variants. Statistical comparisons resample the 21 whole originals with both variants and readers together, 10,000 times. The ranges describe sensitivity to reweighting those fields.

## Trained detector comparison

Both networks receive a support plane and measured intensities standardized from those observations. Direct uses zero-filled missing positions after standardization. Completion fills gaps with a separable 5×5 binomial filter normalized by observed support and restores measured values. The networks share architecture, training schedule and 24 epochs, with separate weights and per-fraction cutoffs. The measured difference covers the full trained pipelines. It does not isolate interpolation at fixed detector weights.

**Pairs list direct / local completion.** These archived medians include normalization, preprocessing, prediction and call selection on one CPU thread. Mask creation, input transfer, acquisition and beam motion are excluded.

| Sampled | Addresses | Precision | Recall | F1 | Mean error, px | Warm ms |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 104,858 | .904 / .907 | .229 / .194 | .365 / .320 | .682 / .661 | 51.25 / 68.88 |
| 15% | 157,286 | .931 / .925 | .569 / .562 | .706 / .699 | .623 / .610 | 51.85 / 70.32 |
| 17.5% | 183,501 | .916 / .915 | .737 / .707 | .817 / .798 | .600 / .596 | 52.20 / 70.91 |
| 20% | 209,715 | .913 / .909 | .824 / .822 | .867 / .863 | .581 / .577 | 52.34 / 71.48 |
| 25% | 262,144 | .902 / .903 | .888 / .887 | .895 / .895 | .573 / .570 | 53.14 / 72.89 |

At 20%, direct achieved **5,166 hits and 491 false calls** versus 5,149 and 516. It missed 1,100 versus 1,117. The paired F1 difference, computed before rounding, was +0.34 percentage points [−0.04, +0.73]. Completion had a slightly lower mean error on matched centers. The 19.14 ms saving is 26.77% of the completed median. Both readers crossed the local pooled screen at 20% among the tested fractions. **Neither cleared both accuracy targets on noisy views alone at any tested fraction.** More sampling did not guarantee higher precision. [Source counts and timing](data/cnn/emseek.csv) · [Paired ranges](data/cnn/effects.csv)

![Paired precision and recall at five sampling fractions. Both networks cross the pooled thresholds at 20%, while noisy precision at 20% is 89.67% direct and 89.46% after local completion.](figures/sampling.png)

The [runnable demonstration](../example/README.md) uses separate physical methods. The [archived protocol and complete accuracy tables](../CNN-METHOD.md) describe the neural comparison. Its fitted weights and training path are excluded. A later cutoff experiment on 17 reused monitoring fields changed direct noisy precision from .887 to .907 and recall from .814 to .770. It sacrificed 112 hits to remove 64 false calls. Those monitoring images informed earlier model selection. No revised result on the 21 assessment originals follows. [Monitoring table](data/monitor/summary.csv)

## Transfer in both directions

The runnable physical readers use the [Continuous rule](READOUT.md) calibrated on a separate synthetic camera. Their results on the same 21 EMSeek originals follow. Each pair is direct / periodic completion. The timings use the earlier readable implementation, including mask generation and packet checks. They cannot be combined with optimized timing on another population.

| Sampled | Precision | Recall | F1 | Mean error, px | Software ms |
|---|---:|---:|---:|---:|---:|
| 10% | .654 / .648 | .019 / .019 | .038 / .036 | 1.084 / 1.136 | 43.07 / 132.36 |
| 15% | .845 / .719 | .070 / .031 | .130 / .059 | .769 / 1.009 | 50.63 / 135.41 |
| 17.5% | .926 / .913 | .299 / .151 | .452 / .259 | .588 / .639 | 55.60 / 140.20 |
| 20% | .938 / .923 | .286 / .191 | .438 / .317 | .586 / .611 | 60.32 / 144.62 |
| 25% | .944 / .949 | .530 / .431 | .679 / .592 | .561 / .565 | 70.75 / 155.61 |

At 20%, physical direct found 1,790 targets in 1,908 calls versus 1,197 in 1,297. Neither reader passed both variants on any of the 21 fields. At exactly 40 inspections per view, each recovered 1,570 targets. At 150, completion found 4,919 versus 4,882. Unequal review burden accounts for part of the apparent gain from the calibrated rule. [Results](data/emseek/summary.csv) · [Paired comparison](data/emseek/paired.csv)

**The reciprocal transfer also failed.** On a different camera simulation with 80 dense fields and 80 intact fields, the archived CNNs at original cutoffs found 2,570 / 3,439 of 11,920 sites on noisy views at 20%, with 50 / 59 intact alerts. Even returning all 150 candidates per field yielded at most 4,089 / 5,260 hits (34.3% / 44.1% recall). No stricter cutoff can add a match to those lists. Imaging law, geometry and label convention changed together. On the separate setup fields no single cutoff met both accuracy floors and the zero-blank-alert requirement. [Transfer table](data/transfer/summary.csv)

## Which completion baseline is fair?

The local comparison is deliberately strong on speed. A support-marked iterative Fourier reconstruction on the same 20% CNN replay had F1 .860 and mean matched error .526 px, with a warm median of 107.28 ms. That path may interest analysts who prioritize localization. [Timings](data/cnn/timing.csv) · [Direct-minus-Fourier effects](data/cnn/effects.csv)

The [organizer-linked FSHNet](https://github.com/icthrm/Sparse-Sampling-Reconstruction) is a reference reconstructor. Its default acquisition uses four random 3-of-64 masks, with possible repeated addresses. It standardizes dense inputs before synthetic sampling and decimates the reconstruction. An earlier exploratory adaptation split one measured budget among four channels, used observation-only input scaling, fine-tuned a published initialization for 12 epochs, retained native-size output and restored measured pixels. External pretraining overlap is unknown. Separate boosted rankers with 150 calls were compared on random rows and eight-pixel bursts at 5%, 10% and 20% on the reused 21 originals. On rows, direct led the adaptation by 8.16 F1 points, yet a hybrid using spectral proposals and measured and reconstructed features led direct by 3.16. Spectral completion led direct by 1.07 on bursts. [Older aggregate contrasts](data/context/alternative-masks.csv). The current interleaved CNN comparison does not establish a win over published FSHNet.
