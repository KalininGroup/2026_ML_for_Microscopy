# Fill the Gaps: results report

Challenge 1.2, Microscopy Hackathon 3. All metrics come from the official, unmodified `evaluate.py`, on missing pixels only unless stated. Commands are in [README.md](README.md), logs in `logs/`, tables in `results/`.

## Summary
- **Reconstruction.** On SICM scenes never seen in training, the U-Net reaches 41.06 dB PSNR and 0.981 SSIM, against 40.08 dB and 0.975 for the best classical method (biharmonic). It wins in 95 % of 408 image-mask cases.
- **Generalisation.** On a dataset kept out entirely (2022 neurons), the gain shrinks but remains: 32.01 against 31.39 dB, better in 84 % of 731 cases.
- **STEM.** Our first model lost to Telea on the test region (22.29 against 23.39 dB). After a fix designed with knowledge of that failure, it reaches 23.68 dB. This second number is not a blind test. A periodic constraint chosen on validation on 18 Dec, now the default, raises the lattice amplitude in the holes from 0.69 to 0.79 of the truth for 0.005 dB (23.67 dB).
- **Uncertainty.** The 90 % intervals contain the truth 92 % of the time on SICM test and 91 % on STEM test, but only 82 % on the held-out dataset. Recalibrating on one full scan of that dataset brings it to 87 % on average, with a large spread; the raw network gives 90 %.
- **Plausible samples (18 Dec).** A stochastic version of the SICM network draws several fills whose texture is much closer to the truth: the official spectrum error drops from 0.181 for the mean to 0.088 for a sample on SICM test. Their value distribution is slightly worse, so the criterion set beforehand is only partly met.
- **Next frame.** On two real time-lapse sequences with 20 % of lines measured, choosing lines from the predicted uncertainty gains 0.8 and 1.6 dB over regular lines, and 3.9 and 4.5 dB over random lines. Also giving the previous frame to the network brings the total to 1.2 and 1.9 dB, of which 0.35 and 0.64 dB come from the previous frame itself. At 10 % of lines, guiding does not always help, and a self-check tried on 18 Dec did not fix it on validation.

## 1. Data and protocol
| Set | Content | Used for |
|---|---|---|
| S1, S3, S6, S7 | 4 SICM time-lapse scenes, 385 frames | training |
| S2 | 1 scene, 20 frames | validation: model choice, calibration, line-selection rule |
| S4, S5 | 2 scenes, 135 frames | test |
| E_2022 | 43 neuron images, 8-bit, other campaign | held-out dataset |
| STEM left / right half | 50-frame HAADF-STEM video of Si-doped graphene | training + validation / test |

- The split is by scene. Consecutive frames correlate at about 0.99, so a split by frame would leak the answer.
- **The official Zenodo record contains no STEM image.** We used the graphene video shipped with challenge 2.2 in the same repository. It is a single sample, so training and test are two fields of view of the same sheet.
- Seven frames were excluded (aborted scans, an edited copy, an exact duplicate).
- Accuracy tables use 12 evenly spaced frames per SICM test scene, all 43 held-out images and 12 STEM crops, each with 17 official mask settings (8 % to 75 % missing). Holes are zeroed before any method sees the image.

![datasets](figures/01_datasets_and_masks.png)

## 2. Method
![method](figures/05_method.png)

1. **Pre-fill** with biharmonic inpainting and with line interpolation.
2. **U-Net** (2.4 M parameters). Inputs: both fills, the mask, a modality flag. Outputs: a correction to the biharmonic fill and a log-variance per pixel. Measured pixels are copied back exactly.
3. **Loss**: per-image log-MSE (which is PSNR), an SSIM term, and a Gaussian likelihood that trains only the variance. A first version with beta-NLL gained much less on validation.
4. **Training masks** come from the official tool: its random mode, plus line patterns, runs and cuts at 10 to 92 % missing. Normalisation uses measured pixels only.
5. **Ensemble** of three networks for SICM, one network for STEM. Each trained 28 to 40 minutes on an Apple M4.
6. **Calibration**: `std = a * sqrt(std_net² + floor²)`, with `a` and `floor` fitted on validation.

One shared SICM + STEM network was slightly worse on validation than one network per modality (SICM 37.18 against 37.35 dB). Training times differed, so this is a practical choice, not a clean ablation. The three SICM networks, trained with different seeds, gave 37.35 dB each on validation.

## 3. Reconstruction accuracy
Mean ± std over images, each image averaged over its 17 masks.

| Set | Method | MSE / range² (×10⁻³) | PSNR (dB) | SSIM | Pearson | NRMSE |
|---|---|---|---|---|---|---|
| SICM test | line interpolation | 0.750 | 38.59 ± 4.26 | 0.963 | 0.935 | 0.0171 |
| | Telea | 0.395 | 38.63 ± 4.35 | 0.968 | 0.944 | 0.0155 |
| | biharmonic | 0.239 | 40.08 ± 4.35 | 0.975 | 0.954 | 0.0124 |
| | **U-Net** | **0.185** | **41.06 ± 4.13** | **0.981** | **0.958** | **0.0110** |
| Held-out dataset | line interpolation | 3.56 | 30.74 ± 3.64 | 0.930 | 0.920 | 0.0400 |
| | biharmonic | 3.05 | 31.39 ± 3.57 | 0.941 | 0.933 | 0.0365 |
| | **U-Net** | **2.45** | **32.01 ± 3.71** | **0.946** | **0.936** | **0.0340** |
| STEM test | biharmonic | 7.79 | 21.72 ± 1.08 | 0.595 | 0.595 | 0.0847 |
| | Fourier (periodic) | 7.65 | 22.43 ± 1.92 | 0.623 | 0.593 | 0.0805 |
| | Telea | 4.95 | 23.39 ± 1.17 | 0.649 | 0.662 | 0.0690 |
| | U-Net, run 1 (blind) | 7.39 | 22.29 ± 2.57 | 0.629 | 0.658 | 0.0811 |
| | **U-Net, run 2 (post-hoc)** | **4.67** | **23.68 ± 1.19** | **0.662** | **0.690** | **0.0668** |

The MSE is divided by the squared value range of each image, because raw units differ between datasets. The mean squared error drops by 22 % on SICM test and 20 % on the held-out dataset against biharmonic, and by 6 % on STEM against Telea. The raw official MSE, in squared image units, is in `logs/mse_table.log`.

The spread between images is large because scenes differ, so the paired comparison is more informative. The U-Net gains +0.98 dB over biharmonic on SICM test (95 % bootstrap interval 0.85 to 1.11), +0.62 dB on the held-out dataset (0.53 to 0.71), and +0.29 dB over Telea on STEM (0.21 to 0.36). These intervals are optimistic, because frames of one scene are not independent.

Running the official command line on 48 separately masked test images gives the same picture: 41.02 dB against 40.00 dB for biharmonic (`logs/official_cli.log`).

![accuracy](figures/02_accuracy_by_mask.png)
![examples](figures/03_reconstructions_and_uncertainty.png)

**The STEM failure.** In run 1 the network beat Telea on the clean-lattice quadrant (24.63 against 24.23 dB) but lost on the quadrant with a large bright Si cluster (19.96 against 22.54 dB). Nothing similar exists in the training region. We then added simulated bright clusters to training and validation, and run 2 reached 22.77 dB there. Lesson: the network is not safe on structures absent from its training set.

**How much is left to gain on STEM?** These frames are dominated by shot noise. Even the smoothed average of the neighbouring true frames, which sees the hidden region, only reaches 22.9 dB (`logs/stem_noise.log`).

## 4. Can the uncertainty be trusted?
| | SICM test | Held-out | STEM test |
|---|---|---|---|
| 90 % interval, observed coverage | 91.6 % | 81.8 % | 91.1 % |
| same, before calibration | 93.1 % | 90.4 % | 92.4 % |
| 95 % interval | 94.2 % | 86.5 % | 95.1 % |
| 68 % interval | 80.9 % | 64.8 % | 68.9 % |
| NLL (errors in units of the data range) | -1.54 | 10.2 | -1.41 |
| Correlation of std with error | 0.56 | 0.57 | 0.37 |

- **Ranking is useful.** On SICM, dropping the 20 % most uncertain pixels cuts the remaining RMSE by about half.
- **SICM errors are not Gaussian.** Most pixels are nearly perfect and a few edges are very wrong, so the 68 % interval is too wide even when the 90 % interval is right. Intervals based on validation quantiles did not transfer better.
- **Calibration does not transfer to a new dataset.** It was fitted on a single validation scene and made the held-out coverage worse than the raw network (82 % against 90 %). The held-out NLL is poor because of a few large, confident errors. The next paragraph tests recalibration.
- The three networks almost always agree: the ensemble spread is about 1 % of the variance. It does not warn about unfamiliar images.

![calibration](figures/04_calibration_sparsification.png)

**Does one full scan fix it? Only partly.** This extra experiment was run after the final evaluation, with its protocol written first (`PROGRESS.md`). We fitted the same calibration on one held-out image and tested it on the others, for all 43 possible choices. Reconstructions do not change.

| Held-out dataset, 90 % interval | Coverage | Range over choices | Mean width (share of range) | NLL |
|---|---|---|---|---|
| calibration from S2 (section above) | 81.8 % | | 3.2 % | 10.2 |
| raw network, no calibration | **90.4 %** | | 6.3 % | **2.5** |
| recalibrated on 1 full scan | 87.4 ± 6.3 % | 73.7 to 97.8 % | 5.1 % | 4.7 |
| recalibrated on 3 full scans | 89.1 ± 3.5 % | 80.9 to 95.9 % | 5.1 % | 2.9 |
| recalibrated on 5 full scans | 88.8 ± 3.0 % | 81.1 to 94.1 % | 5.0 % | 2.7 |

- One scan beats the S2 calibration for 79 % of the choices, but beats the raw network for only 5 %.
- With one scan, 58 % of the choices land within 5 points of 90 %; with three scans, 84 %.
- Advice for a new instrument: start from the raw uncertainty (now the default of `reconstruct` in the code; a choice made after seeing this result), and recalibrate only once several full scans exist. The benefit is then narrower intervals (about 19 % narrower), not better coverage.
- Images that look like the calibration image (correlation above 0.9) were left out of its test set. 3 and 5 scans use 43 random draws.

## 5. How few lines, and which pattern?
Smallest tested fraction of the scan that reaches the target mean SSIM on missing pixels, U-Net:

| Target | Pattern | SICM test | Held-out | STEM test |
|---|---|---|---|---|
| SSIM 0.90 | regular lines | 10 % | 20 % | 75 % |
| | random lines | 10 % | 20 % | not reached at 90 % |
| | pixel runs | 10 % | 10 % | 90 % |
| SSIM 0.95 | regular lines | 10 % | 33 % | not reached |
| | random lines | 20 % | 50 % | not reached |
| | pixel runs | 10 % | 33 % | not reached |

- 10 % was the lowest fraction tested.
- **Spread the gaps.** At 10 % measured on SICM test: pixel runs 40.5 dB, regular lines 37.6 dB, random lines 35.0 dB. Random lines leave wide gaps. Pixel runs do best, but a real scanner gains little time by skipping pixels inside a line.
- At a given budget the pattern matters more than the method. The U-Net rarely lowers the required budget by a full step compared with biharmonic; it mostly improves quality at the same budget.
- STEM SSIM is limited by noise, so a 0.90 target says more about the noise than about the lattice.

![budget](figures/06_budget_curves.png)

## 6. Which lines to skip in the next frame?
**Rule.** Take the last reconstruction, "virtually scan" it with a regular grid, and read the predicted variance per row. Place more lines where it is high: density proportional to the square root of the variance, plus a minimum everywhere. The rule was fixed on the validation sequence. It never sees a true frame, only its own past reconstructions (closed loop).

**Result** on the full test sequences (54 and 79 predicted frames; S4 is recorded about every 8 minutes, S5 has no timestamps). Gain in PSNR over regular lines at the same budget, whole frame without 4 border rows:

| Budget | Strategy | S4 | S5 |
|---|---|---|---|
| 10 % | guided | +0.11 ± 0.58 | +2.71 ± 1.74 |
| | guided + previous frame as network input | +0.30 ± 0.69 | +3.11 ± 1.79 |
| 20 % | guided | +0.84 ± 0.66 | +1.65 ± 1.12 |
| | guided + previous frame | +1.16 ± 0.58 | +1.94 ± 1.02 |
| 30 % | guided | +1.09 ± 0.68 | +1.61 ± 1.18 |
| | guided + previous frame | +1.26 ± 0.71 | +1.81 ± 1.11 |

**Where does the gain with the previous frame come from?** Part of it is the extra input, not the choice of lines. With the previous frame given to the network in both cases:

| Budget | Part of the gain | S4 | S5 |
|---|---|---|---|
| 10 % | previous frame alone (regular lines) | +0.67 | +1.05 |
| | choice of lines | **-0.37** | +2.06 |
| 20 % | previous frame alone (regular lines) | +0.35 | +0.64 |
| | choice of lines | +0.81 | +1.30 |
| 30 % | previous frame alone (regular lines) | +0.11 | +0.37 |
| | choice of lines | +1.15 | +1.44 |

- At 20 % and 30 %, both parts help on both sequences, and the choice of lines helps on 91 to 96 % of the frames.
- **At 10 % on S4, choosing the lines is worse than regular lines** once the network has the previous frame (better on only 30 % of the frames). With so few lines, regular spacing is the safer choice there.
- By linear interpolation between the tested budgets, 20 % guided lines match about 25 % (S4) and 27 % (S5) regular lines.
- At 10 % on S4 the guided rule brings almost nothing, and SSIM drops by 0.009.
- **A self-check did not fix it (18 Dec).** Keeping the guided rows only when the model predicts a lower error with them than with regular rows lost 0.56 dB at 10 % on the validation sequence (0.19 dB with the previous frame). So it was not adopted and not tested (`logs/next_frame_val_checked.log`). The predicted variance does not tell when guided rows will fail.
- An explicit motion term did not help on validation, so it is not used. The rule follows the cell because the uncertainty follows its edge.
- A glitch can mislead it. Frame 34 of S5 has a few corrupted scan lines. One was measured, so the rule put 16 of its 40 lines there in frame 35. The rule lost 1.4 and 1.0 dB on those two frames, then recovered.
- This experiment uses one network, not the ensemble.

**A correction worth knowing.** Our first run showed +4.1 dB on S4 at 30 %. Most of it was an artefact: the first scan line has an instrumental offset, and our rule happened to measure it. Now every strategy must measure the first and last rows. The old run is kept in `results/next_frame_run1_border_artefact.csv`.

![next frame](figures/07_next_frame_gain.png)
![chosen lines](figures/07b_next_frame_lines.png)

## 7. Physical plausibility
**STEM lattice**, measured on filled pixels only (4 mask settings):

| | Lattice peak amplitude / truth | Peak / background (truth: 3.62) | Spectrum error |
|---|---|---|---|
| biharmonic | 1.10 | 2.68 | 0.257 |
| Telea | 0.81 | 3.02 | 0.273 |
| Fourier (periodic) | 0.58 | 5.32 | 0.330 |
| U-Net mean | 0.69 | 3.67 | 0.315 |
| U-Net sample | 0.77 | 2.81 | 0.062 |

The U-Net keeps the lattice peaks as visible above the background as in the truth, but **damps their amplitude by about 30 %**. When unsure, the mean prediction fades towards a flat value.

**Does a periodic constraint fix it? Yes for the amplitude, at a small cost in accuracy.** This extra experiment was run after the final evaluation, with its choice rule written first (`PROGRESS.md`). We trained two variants of the STEM network, 28 minutes each:
- *lattice input*: the network also receives the periodic part of the image, estimated by Fourier filtering from the measured pixels only;
- *lattice input + loss*: the training also penalises a wrong energy of the lattice peaks inside the holes.

| STEM network | Validation PSNR (dB) | Validation peak amplitude / truth | Test PSNR (dB) | Test SSIM | Test peak amplitude / truth |
|---|---|---|---|---|---|
| **kept network (`stem_v3`)** | **20.66** | 0.67 | **23.68** | 0.661 | 0.69 |
| lattice input | 20.64 | 0.72 | 23.68 | 0.662 | 0.75 |
| lattice input + loss | 20.58 | **1.10** | 23.57 | 0.660 | **1.06** |

- **We kept the network trained without them.** The rule allowed a loss of at most 0.05 dB and 0.001 SSIM on validation. The lattice loss costs 0.08 to 0.09 dB there. The lattice input alone narrowly misses the rule (amplitude gain 0.048 for a required 0.05, SSIM 0.0012 lower on images with simulated clusters).
- The lattice input adds little because the network already finds the lattice by itself, better than the Fourier estimate (correlation with the neighbouring frames 0.40 against 0.28, on validation).
- If the lattice amplitude matters more than the pixel error, the last variant is the better choice (`models/stem_v4b.pt`). It overshoots by 19 % on pixel runs. On this test it stays above Telea (23.57 against 23.39 dB).
- As for run 2, the test region had already been seen, so these test scores are not blind.

**A periodic constraint without retraining (18 Dec).** In the holes, we add beta times the lattice part of the U-Net fill: the fill kept only at its lattice peaks, 6 in each of the first two graphene rings, found on the image itself. beta was chosen on the validation quadrant with the rule above, written before the run (`PROGRESS.md`). The test ran once (`logs/stem_periodic_val.log`, `logs/stem_periodic_test.log`).

| beta | Validation PSNR (dB) | Validation, simulated clusters: PSNR change (dB) | Validation peak amplitude / truth | Test PSNR (dB) | Test SSIM | Test peak amplitude / truth |
|---|---|---|---|---|---|---|
| 0 (network only, `stem_v3`) | 20.66 | +0.00 | 0.67 | 23.68 | 0.661 | 0.69 |
| **0.25 (chosen by the rule, now the default)** | 20.66 | -0.02 | 0.83 | 23.67 | 0.662 | 0.79 |
| 0.5 (lattice-preserving option) | 20.65 | -0.08 | 0.98 | 23.65 | 0.662 | 0.89 |

- The rule picks 0.25: it costs at most 0.02 dB on validation and nearly halves the amplitude gap there (0.33 to 0.18). 0.5 brings the validation amplitude to 0.98 but costs 0.08 dB on images with simulated clusters, above the limit.
- On test, beta 0.25 costs 0.005 dB on average, and beta 0.5 costs 0.03 dB. `reconstruct()` now applies 0.25 to STEM; 0.5 is one argument away.
- Retraining with the lattice loss restores more (1.06) but costs more (0.11 dB). The trade-off is expected: when the phase of the lattice is uncertain, the most accurate average is a faded one.

**Samples instead of one average.** Adding noise drawn from the predicted uncertainty gives a STEM texture close to the real one (spectrum error 0.062 against 0.315), at a cost of 3 dB in PSNR. On SICM the same recipe fails: it adds too much mid-frequency roughness (spectrum error 0.192 against 0.181). A real generative model is needed there.

**SICM texture.** The height histogram is preserved (distribution distance 0.0015 over the 17 masks of section 3). Fine texture is smoother than reality, as with biharmonic.

**A learned sampler for SICM (18 Dec).** The noise recipe failed because SICM errors are not simple noise. We trained a stochastic version of the SICM network instead: the same U-Net with two noise inputs, fine-tuned from `sicm_v2` for 25 minutes with an energy score on 8 x 8 patches of the holes (`src/train_es.py`, `logs/train_sicm_es.log`). The energy score is a proper scoring rule: it is lowest when the samples follow the true conditional distribution. Each call then draws one plausible fill. The protocol and the success criterion were written before the run, and the test ran once on the cases above (`src/plausibility_es.py`, `logs/plausibility_es.log`). Sample scores are averaged over 4 draws per case. The mean's numbers differ from section 3 because the cases differ: 12 test images and 4 mask settings here, 24 images and 17 settings there.

| SICM test, 48 cases | U-Net mean | biharmonic | noise sample (17 Dec) | **learned sample (18 Dec)** |
|---|---|---|---|---|
| Spectrum error (lower = closer texture) | 0.181 | 0.172 | 0.193 | 0.088 |
| Distribution distance (lower = closer values) | 0.0023 | 0.0028 | 0.0041 | 0.0033 |
| Gradient correlation | 0.713 | 0.698 | 0.581 | 0.624 |
| PSNR (dB) | 39.31 | 38.70 | 33.92 | 36.07 |

- **The texture is much closer to the truth.** The spectrum of a sample follows the truth up to about 0.35 cycles per pixel, where the mean loses its fine detail. The spectrum error halves, and a sample beats the mean on it in 77 % of the test cases. On the held-out dataset it drops from 0.280 to 0.207 (90 % of 172 cases). There, the old noise recipe has an even lower spectrum error (0.183), but at a larger cost in accuracy (27.16 against 28.86 dB) and in the distribution of values (0.0086 against 0.0077).
- **The values are slightly off.** The distribution distance is worse than the mean's (sample better in only 8 % of test cases). So the criterion set beforehand is only partly met.
- **Each sample is less accurate than the mean**, by 3.2 dB here, as expected: a sample adds the detail the mean cannot know. The mean of 16 samples is 0.44 dB below the U-Net mean, so the samples complete the deterministic network rather than replace it.
- **The spread of 16 samples is a second uncertainty map.** It correlates with the error at 0.56 on test (0.50 held-out). Their 5-95 % range holds the truth 85 % of the time on test and 74 % on the held-out dataset; perfect samples would give 81 % with only 16 of them (`logs/sample_coverage_reference.log`). They are slightly cautious on test and too confident on new data, like the calibrated network.

![samples](figures/10_sicm_samples.png)

![lattice](figures/08_stem_lattice.png)
![texture](figures/09_spm_texture.png)

## 8. Limitations
- Two SICM test scenes and one STEM sample. The number of independent samples is small.
- The STEM score of run 2 and the calibration floor were both designed after seeing run 1 on the test set. The SICM accuracy numbers did not change between runs.
- Large holes are still hard: on SICM test `lakes`, the U-Net is slightly below biharmonic on average.
- Regular-line masks from the tool always drop row 0, which carries the offset described above. This affects all methods equally in section 3; the budget study uses an offset that keeps row 0.
- The held-out set holds 8 pairs of similar images (correlation above 0.9), two of them almost identical, so it counts for slightly fewer than 43 independent images.
- Line skipping was simulated from complete scans. Real time savings depend on the scanner.

## 9. Next steps
1. A stronger generative model (for example diffusion) for SICM: the learned sampler of section 7 gets the texture right, not yet the distribution of values.
2. Larger masks in training, since large holes are where the SICM model falls slightly behind biharmonic.
3. A calibration that transfers: fitted on several scenes instead of one, with a detector for unfamiliar images.
4. More STEM materials, and a test on a live microscope.

Data: SICM images dataset, LBNI, EPFL (Zenodo 24306933, CC BY-SA 4.0). STEM video: challenge 2.2 of the hackathon repository (Valleti, Ziatdinov, Kalinin, Science Advances 2021).
