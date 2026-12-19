# Twist or drift? Inferring graphene twist angles

Ricardo Fitas · Machine Learning for Microscopy Hackathon 3 · Challenge 2.3

**The same simulated sample gives two twist angles.** A fit to a noiseless tunnelling map chooses 1.04°. Keep every bias value but crop the gate voltage from the full sweep to −32 through −16 V. The fit now chooses 1.00°. Neither the instrument nor the simulated material changed. Only the pixels available to the estimator did.

[Try the crop and compare detectors](https://github.com/ricardofitas/twist-or-drift/raw/refs/heads/main/demo/explore.html) · [Reproduce the two predictions](README.md#reproduce-the-two-tables) · [Data, literature and contributions](NOTICE.md)

## Finding a spectrum that is in the library

In twisted bilayer graphene, peaks in tunnelling conductance shift abruptly as the sample fills with electrons. These cascades depend on twist angle θ, dielectric screening ε and tunnelling ratio w₀/w₁. Uncertain gate calibration can move apparent jumps along the filling axis.

For each of 86 material templates we fit the conversion from gate voltage to filling, the energy shift, instrumental resolution and the background. We reuse the mismatch at each accessible filling to test 1,000 gate calibrations per template. We combine evidence across instrument profiles and choose the triple most likely to meet the challenge tolerances.

| Simulated evaluation | Maps | Supplied correlation baseline | Joint fit |
| --- | ---: | ---: | ---: |
| [Official development](results/metrics.json) | 60 | 83.3% | 100% |
| [Held-out instrument draws](results/metrics.json) | 240 | 82.1% | 100% |
| [Balanced audit](audit/audit.json) | 1,032 | 83.0% | 100% |
| [Fresh confirmation](audit/confirm.json) | 1,032 | 85.0% | 100% |

These are weighted near-hit rates. The joint fit also recovered all three parameters exactly on every row. Each audit crosses 86 spectra, four instrument profiles and three levels of difficulty. Profiles with gate distortion account for 129 of the first 133 baseline misses. The first audit gain is 17.0 percentage points, with a 95% interval of 14.7 to 19.4 from 10,000 resamples of whole spectra.

On the 240 local draws a learned comparator reached 99.4%. Fixing gate calibration lowered the joint score to 93.5%, and removing each correct template reduced it to 88.3%. The [official 240 unlabelled cases](results/predictions.csv) use the replacement split from 15 December. Their score remains unknown.

## What happens when the solver changes?

We simulated the same instrument using a continuous-time quantum Monte Carlo (CT-QMC) spectrum supplied by L. Crippa. The library used for fitting relies on iterative perturbation theory (IPT). Without adding noise, 177 of 196 overlapping windows changed the fitted angle relative to the full survey. In 82 windows the change was at least 0.04°. Two matched IPT controls changed in no window. The windows are correlated views of one signal.

![A fixed CT-QMC signal produces different twist estimates across gate and bias windows. Two signals generated from the candidate library keep their original angles.](visuals/windows.svg)

The spectra also differ in where the dominant peak leaves zero bias. On the electron side, IPT departs earlier in three of four filling intervals. Estimates based on the largest jump can instead capture a switch between peaks at opposite edges of the bias range. We mark these cases as censored.

## Predicting measured devices

We fitted each scan separately, averaging the winning parameters over contiguous blocks of gate columns. The fitting agent locked the four estimates before seeing the published angles. Earlier exploration of these devices is disclosed below.

| Device | Survey | Finer scan | Published reference |
| --- | ---: | ---: | ---: |
| [Wong et al.](https://doi.org/10.1038/s41586-020-2339-0) | 1.0249° | 1.0118° | 1.06° |
| [Oh et al.](https://doi.org/10.1038/s41586-021-04121-x) | 1.0367° | 1.0640° | 1.13° |

The [fixed estimates](real_predictions.csv) have a mean absolute error of 0.06065°, compared with 0.045° for always reporting 1.05°. Oh lies outside the original library. Extending its range to 0.96–1.14° improved the held-out spectral fit in one analysis but moved the joint Oh optimum down to 0.96°. The uncertainty scales include several sensitivities. Four scans on two devices cannot establish their coverage.

## A more specific question for the microscope

Can we detect a change of 0.02° between scans? On 7,680 paired comparisons in 11 reserved parameter families, direct alignment improved mean within-family ROC area from 0.809 to 0.996 against unchanged controls. Changing other material properties also moves the spectrum. In a separate study we trained classifiers on all eight combinations of changes in angle, screening and tunnelling ratio. With previously unseen screening and ratio values, this raised conditional ROC area from 0.610 to 0.952 against other material changes.

A ranking is only part of the decision. In a test on 96 new parameter settings with the same solver convention, a threshold fixed in advance reduced false alarms from 493 to 66 per 3,072 negatives when both competing parameters changed. It retained 2,212 of 3,072 true angle changes. That protection can disappear under a different physical model or a reversal of the numerical sweep.

We tested that vulnerability in [64,512 paired comparisons](results/path_effect/summary.json). At the detector's original zero threshold, holding twist fixed while changing other material parameters gave a 3.95% false alarm rate when the second scan came from an independent upward sweep. Reversing the sweep raised it to 24.42%. The 95% interval for the increase spans 17.36 to 23.73 percentage points across 11 simulated material families. A numerical ambiguity can imitate a material change.

In a separate [test of 405,504 simulated pairs](limit/README.md), we used the first scan to weight two detectors. A stricter rule reduced the worst native false-alarm rate from 5.58% to 3.52% on the same fresh acquisitions. Across 48 conditions both grids stayed below 4% while detecting at least 57% of changes. A single threshold also passed the 5% target. The 95% interval for the worst native rate reaches 7.01%. We tested fresh observations of familiar materials. On a [separate reversal test](results/mixpath/summary.json), even retraining retained just 12.5% sensitivity in the presence of other parameter changes.

**Practical recommendation.** Compare scans over the same voltage window. Crop a single survey to that window and repeat the fit before attributing a shift to the sample. Report the false-alarm rate for the competing changes a real experiment could encounter.

Ricardo Fitas selected the challenge and directed the project. Earlier exploratory work examined calibration and transfer between the Wong and Oh scans. Claude Code and OpenAI Codex contributed substantially to the method, implementation, experiments, analysis and writing. [Acknowledgements, sources and prior work](NOTICE.md) include [Rai, Crippa et al.](https://doi.org/10.1103/PhysRevX.14.031045), the [challenge kit](https://github.com/omniscale-ai/cascade-hunters), [IPT solver](https://github.com/omniscale-ai/tbg-ipt) and [pinned data](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc).
