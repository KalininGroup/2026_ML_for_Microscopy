# Challenge 1.25 · Detecting defects from sparse STEM measurements

Jie Fan and Hairong Qi’s [challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.25_Reconstruction-Free%20Defect%20Detection%20from%20Sparse%20STEM%20Measurements/1.25_README.md) asks when an analyst can locate candidate defects without first completing the image. A fair comparison starts with the same observed intensities at the same addresses. Physical models, mask-aware representations and learned approaches are in scope.

## How we evaluated the question

- **Sampling.** The [five predefined masks](INPUTS.md) cover 10%, 15%, 17.5%, 20% and 25% of a 1,024 × 1,024 raster. A different mask or noise realization does not create a new specimen.
- **Comparison.** The [archived detector comparison](science/EMSEEK.md) includes direct, local-fill and Fourier-fill CNNs with separate fitted weights. Each retains the measured values and mask. The [runnable physical comparison](README.md) uses lattice scoring and a periodic reconstruction control. The organizer-linked [FSHNet](https://github.com/icthrm/Sparse-Sampling-Reconstruction) is a reference reconstructor. The current controls use project implementations. No superiority over the published FSHNet method follows.
- **Scoring.** Match up to 150 proposals one-to-one within three native pixels. Report precision, recall, F1, distance among matches and warm processing time. We chose the 90% precision, 75% recall and 100 ms warm-median criteria. These are project-specific thresholds.
- **Grouping.** All views of each of the 21 previously studied EMSeek originals stay together. They are simulations. The historical ID split cannot guarantee independence between simulation families. The [archived protocol](CNN-METHOD.md) gives the excluded IDs and separate calibration rule.

## What the evidence supports

The [saved CNN results](../paper/comparison.csv) show a 19.14 ms reduction in median processing time at 20% sampling compared with local completion. The paired F1 interval includes zero. Neither direct nor local detection reached both accuracy targets on added-noise views alone at any tested setting.

On those same 21 fields the physical direct reader found 1,790 of 6,266 annotation appearances with 118 false calls. Completion found 1,197 with 100 false calls. With 40 inspections per view both found 1,570. The [optimized physical timing](optimized/EVIDENCE.md) of 38.83 versus 59.51 ms used 48 different simulated fields. There is no measured dose saving or established universal sampling minimum.

[Evidence guide](RELEASE.md) · [Source revisions and rights](ATTRIBUTION.md) · [Prior work](PRIOR-WORK.md) · [Human and AI contributions](../CONTRIBUTIONS.md)
