# Sparse STEM · How the archived CNN comparison was scored

**What can be checked today?** The [notebook](Study.ipynb) starts with the archived comparison. From the repository root, `python3 -IBS check_results.py` verifies counts, precision, recall, F1, timings, Figure 2 and signed contrasts. Tables below come from [all 30 archived rows](science/data/cnn/emseek.csv). The [physical reader](example/README.md) has its own input and predictions.

The paper’s original CNN fitting and inference code, per-field predictions, trained weights and Fourier training path are absent. A later two-model wrapper was tested only with artificial inputs and is excluded. No bundled command reconstructs the original CNN fits, inference times or field-level uncertainty draws. The protocol below describes how to interpret or independently evaluate the design.

## Data and grouping

Use only data you have permission to access. [EMSeek, Chen, Yuan and You](https://doi.org/10.1126/sciadv.aed0583) supplied grayscale images and class-zero bounding boxes. Use the repository’s [pinned WSe₂ snapshot](https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2) if authorized. The matching revision is `8f4a987c78af743098459e5d467f2c1b5f5c11b3`. The original retrieval commit was not recorded.

The [source and rights record](ATTRIBUTION.md) links the two folders, version identifiers and notices. Keep the original bytes of `image/1.png` through `image/107.png` and the corresponding `bbox/*.txt` files with unpadded IDs. Each image is 1,024 × 1,024. Multiply normalized YOLO center coordinates by 1,024 to get native pixel positions. The images correspond to 8-bit conversions of the [Khan et al. CycleGAN simulations](https://doi.org/10.1038/s41524-023-01042-3) in [Lee et al.’s source deposit](https://doi.org/10.5281/zenodo.7696721). Image provenance alone cannot validate each annotation. No EMSeek image or label file is distributed here.

| Original IDs | Number | Historical role |
|---|---:|---|
| 1–48 | 48 | Fit the networks |
| 49–65 | 17 | Select checkpoints |
| 66–74 | 9 | Calibrate score cutoffs |
| 75–86 | 12 | Excluded because of [earlier uses](science/EMSEEK.md) |
| 87–107 | 21 | Retrospective evaluation on previously studied simulations |

Keep every view, mask and crop of a field together. Shared simulation ancestry across IDs is possible. Group known relatives by parent or sequence before a new experiment. The 21 originals provide no independent intact-field panel.

## Controlled inputs

For each field and fraction, all three pipelines see the same addresses and intensities. The sampling rule tests the residue of `column + slope × row + phase` modulo 40. Each 128-row strip has a separate phase. Use the same seeded generator to sample any necessary address additions or removals without replacement until the prescribed count is exact. The [mask and noise functions](core/readers/benchmark.py) and [interleaves](core/readers/compare.py) implement the same observation convention in the physical replay.

| Sampled | Positions | Slope | Retained residues |
|---:|---:|---:|---|
| 10% | 104,858 | 3 | 0, 10, 20, 30 |
| 15% | 157,286 | 4 | 0, 6, 13, 20, 26, 33 |
| 17.5% | 183,501 | 3 | 0, 5, 12, 17, 22, 29, 34 |
| 20% | 209,715 | 2 | 0, 5, 10, 15, 20, 25, 30, 35 |
| 25% | 262,144 | 7 | 0, 4, 8, 12, 16, 20, 24, 28, 32, 36 |

For assessment, the NumPy mask seed sequence is `[24081507, field_id, 0, n]` where `n` counts retained residues. Use the same mask twice, once at native intensity and once with independent Gaussian read noise of SD 0.25 times the sampled intensity SD. The noise seed appends `955`. The two views share the same positions and labels and count as one field for resampling.

## From a measurement to a call

1. Standardize intensities using measured pixels only. Keep the binary support mask in a second plane. An observed mean is encoded as `(0, 1)`. An unobserved location in the direct reader is `(0, 0)`.
2. The local comparator fills gaps with the outer product of `[1, 4, 6, 4, 1]` over a 5 × 5 neighborhood. Normalize by the sum of weights on observed pixels and use standardized zero if that sum vanishes. Fourier filling estimates periodic structure using a training-derived power spectrum and smooths residuals. Both restore measured intensities and keep the original mask.
3. Each CNN has its own fit. Pack the two planes of a 4 × 4 cell into 32 channels. A convolution, two residual blocks and a prediction head produce a score and two center offsets. The detector has 47,555 trainable parameters. It uses focal classification loss and smooth L1 offset loss. The archived direct and local runs used 256 × 256 crops, batches of 16 and 24 epochs with AdamW. Learning rate decayed from 0.0035 to 0.00012 with a cosine schedule. The first minimum monitoring loss selected the checkpoint.
4. Retain ranked local maxima and report at most 150 coordinates per view. For each method and fraction, select the lowest calibration cutoff with ≥30 matches and ≥91.5% pooled precision. Keep tied scores together. Freeze it before assessment. The **evaluation** targets are ≥90% precision and ≥75% recall. Our separate speed criterion is a warm median below 100 ms.
5. Maximize one-to-one matches within 3 native pixels, then minimize total matched distance. Precision = hits / calls. Recall = hits / targets. F1 = 2 × hits / (calls + targets). Mean localization error uses only that method’s matches. Scores rank sites for inspection without identifying chemical species.

## All five tested settings

Native and noisy views each have 3,133 target appearances. The pooled total of 6,266 repeats the same annotations. The grouped bootstrap resampled 21 original fields 10,000 times, keeping methods and views together. It describes reweighting these reused fields. New calibrations and new instruments lie outside it.

### Both views pooled

| Mask | Reader | Calls | Hits | False | Missed | Precision | Recall | F1 | Error, px | Time, ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | Direct | 1,587 | 1,434 | 153 | 4,832 | 90.36% | 22.89% | 0.3652 | 0.682 | 51.25 |
| 10% | Local | 1,343 | 1,218 | 125 | 5,048 | 90.69% | 19.44% | 0.3201 | 0.661 | 68.88 |
| 15% | Direct | 3,829 | 3,566 | 263 | 2,700 | 93.13% | 56.91% | 0.7065 | 0.623 | 51.85 |
| 15% | Local | 3,809 | 3,523 | 286 | 2,743 | 92.49% | 56.22% | 0.6994 | 0.610 | 70.32 |
| 17.5% | Direct | 5,040 | 4,617 | 423 | 1,649 | 91.61% | 73.68% | 0.8167 | 0.600 | 52.20 |
| 17.5% | Local | 4,837 | 4,428 | 409 | 1,838 | 91.54% | 70.67% | 0.7976 | 0.596 | 70.91 |
| 20% | Direct | 5,657 | 5,166 | 491 | 1,100 | 91.32% | 82.44% | 0.8666 | 0.581 | 52.34 |
| 20% | Local | 5,665 | 5,149 | 516 | 1,117 | 90.89% | 82.17% | 0.8631 | 0.577 | 71.48 |
| 25% | Direct | 6,169 | 5,564 | 605 | 702 | 90.19% | 88.80% | 0.8949 | 0.573 | 53.14 |
| 25% | Local | 6,153 | 5,558 | 595 | 708 | 90.33% | 88.70% | 0.8951 | 0.570 | 72.89 |

The [timing record](science/data/cnn/timing.csv) indexes the mask by `n`. Warm median wall time on one CPU thread includes normalization, filling where applicable, inference and selection. It excludes mask generation, data transfer, acquisition, I/O, matching and human review. No variant-specific times were archived.

### Added noise only

| Mask | Reader | Calls | Hits | False | Missed | Precision | Recall | F1 | Error, px |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | Direct | 769 | 684 | 85 | 2,449 | 88.95% | 21.83% | 0.3506 | 0.691 |
| 10% | Local | 640 | 572 | 68 | 2,561 | 89.38% | 18.26% | 0.3032 | 0.671 |
| 15% | Direct | 1,869 | 1,721 | 148 | 1,412 | 92.08% | 54.93% | 0.6881 | 0.630 |
| 15% | Local | 1,841 | 1,681 | 160 | 1,452 | 91.31% | 53.65% | 0.6759 | 0.616 |
| 17.5% | Direct | 2,485 | 2,233 | 252 | 900 | 89.86% | 71.27% | 0.7949 | 0.607 |
| 17.5% | Local | 2,376 | 2,141 | 235 | 992 | 90.11% | 68.34% | 0.7773 | 0.603 |
| 20% | Direct | 2,818 | 2,527 | 291 | 606 | 89.67% | 80.66% | 0.8493 | 0.588 |
| 20% | Local | 2,808 | 2,512 | 296 | 621 | 89.46% | 80.18% | 0.8456 | 0.585 |
| 25% | Direct | 3,096 | 2,732 | 364 | 401 | 88.24% | 87.20% | 0.8772 | 0.577 |
| 25% | Local | 3,077 | 2,727 | 350 | 406 | 88.63% | 87.04% | 0.8783 | 0.574 |

<details>
<summary>Native simulated views only</summary>

| Mask | Reader | Calls | Hits | False | Missed | Precision | Recall | F1 | Error, px |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | Direct | 818 | 750 | 68 | 2,383 | 91.69% | 23.94% | 0.3797 | 0.674 |
| 10% | Local | 703 | 646 | 57 | 2,487 | 91.89% | 20.62% | 0.3368 | 0.652 |
| 15% | Direct | 1,960 | 1,845 | 115 | 1,288 | 94.13% | 58.89% | 0.7245 | 0.617 |
| 15% | Local | 1,968 | 1,842 | 126 | 1,291 | 93.60% | 58.79% | 0.7222 | 0.605 |
| 17.5% | Direct | 2,555 | 2,384 | 171 | 749 | 93.31% | 76.09% | 0.8383 | 0.594 |
| 17.5% | Local | 2,461 | 2,287 | 174 | 846 | 92.93% | 73.00% | 0.8177 | 0.590 |
| 20% | Direct | 2,839 | 2,639 | 200 | 494 | 92.96% | 84.23% | 0.8838 | 0.575 |
| 20% | Local | 2,857 | 2,637 | 220 | 496 | 92.30% | 84.17% | 0.8805 | 0.571 |
| 25% | Direct | 3,073 | 2,832 | 241 | 301 | 92.16% | 90.39% | 0.9127 | 0.570 |
| 25% | Local | 3,076 | 2,831 | 245 | 302 | 92.04% | 90.36% | 0.9119 | 0.566 |

</details>

## Check the decisive row

At 20%, direct F1 = 10,332 / 11,923. Local F1 = 10,298 / 11,931. The difference of unrounded ratios is +0.3431 percentage points, reported as +0.34. The [paired 95% interval](science/data/cnn/effects.csv) of −0.04 to +0.73 points includes zero and falls inside our ±1-point tolerance. Use rows `screened, 8, -1, primary, local_marked` for this comparison. The corresponding `marked` row is the Fourier contrast. The [three-arm table](../paper/comparison.csv) contains all three 20% count and localization records.

The masks and score cutoffs varied across the grid. At 17.5%, pooled direct recall was 73.7%. At 20% both readers passed the pooled criteria, but noisy-only precision remained below 90%. Neither passed both accuracy thresholds on noisy views at any setting. There is no universal minimum or hardware dose claim. Check [transfer and intact-field failures](science/EMSEEK.md) before applying a shortlist to a new material or camera.
