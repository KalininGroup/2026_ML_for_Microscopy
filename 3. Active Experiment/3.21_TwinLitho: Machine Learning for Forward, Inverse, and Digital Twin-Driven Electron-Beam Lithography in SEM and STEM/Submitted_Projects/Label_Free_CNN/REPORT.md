# TwinLitho challenge 3.21: submission report

Christian Querrey, ML for Microscopy Hackathon 3, December 2026

## Summary

A small CNN, trained without labels through a differentiable copy of the simulator, predicts dose maps that print every nominal test layout. On 300 fresh layouts it reaches IoU 0.968 in 12 ms per layout, against 0.324 in 104 ms for the 35-step physics baseline. A physics optimizer with the same loss reaches 0.975 in 295 ms. Under an unknown process shift all planners are limited by drift error; a one-exposure feedback step (reported separately) recovers IoU 0.87 to 0.99.

## 1. Method

**Inputs and constraints.** Each planner receives the 80 × 80 binary target and the nominal process only. Dose maps are bounded to [0, 4] by construction (clipping or `4·sigmoid`). The simulator and the scoring code are unchanged.

**1.1 Tuned baseline.** The baseline matches an exposure of 1.4 inside the target. A sweep on validation layouts gave an optimum at 2.2 ("Physics 35 level 2.2"). Steps and dose penalty had little effect.

**1.2 Developed-pattern optimizer.** Projected Adam (60 steps, learning rate 0.08) on

L(d) = mean over process models k of mean[(σ(c·(F_k d − 1)) − t)²]

with F_k the forward model, t the target and the contrast c raised linearly from 4 to 12. The gradient uses the simulator's adjoint. The start point is the level-2.2 exposure-matching solution, because the smooth threshold has no gradient where nothing prints. One model (nominal) is used for planning; five for the robust variant.

**1.3 CNN.** Fully convolutional: 5 layers of 32 filters (5 × 5, ReLU) and a `4·sigmoid` output layer; 106,561 weights. Four input channels: target, target blurred by the core kernel, target blurred by the halo kernel, and the adjoint of the target. Training uses no labels: the predicted dose passes through a TensorFlow copy of the forward model (checked against the NumPy simulator to 1e-4) and the loss is L above. An exposure-matching term (level 2.2) is added and faded out over the first 30% of epochs; without it training collapses to zero dose. Data: 900 layouts (seeds 1000 to 1299 of lines, dots, rings), 30 epochs, batch 16, Adam 1e-3 then 3e-4, about 17 minutes on CPU.

- **CNN (headline):** loss on the nominal process.
- **CNN robust (comparison):** loss averaged over nominal and the four corners of gain ±10% and core blur ±15%. The range reflects moderate tool variation (beam current and resist sensitivity within 10%, spot size within 15%) and was not taken from the public shifted process.
- **CNN + refine 5 (hybrid):** CNN dose followed by 5 developed-pattern optimizer steps (learning rate 0.04, contrast 12).

**1.4 Feedback extension (advanced extension; separate table).** One simulated test exposure of a known calibration mark on the scored tool: a pad with a dose ramp (edge position encodes gain) and five lines of width 1 to 6 pixels with a dose ramp along their length (cut-off encodes blur). Only the binary developed image is observed. Integer drift, gain and core blur are fitted by cross-correlation inside a coarse-to-fine grid search (0.1 s). The CNN dose is then shifted by the drift error, scaled by the gain ratio and refined for 5 steps on the estimated process; alternatively the optimizer plans directly on the estimated process. Halo width and fraction are assumed unchanged.

## 2. Reproduction

See `README.md` for the environment, the single run command, seeds, split definitions, the timing protocol and hardware (Intel i7-10875H, no GPU). The notebook runs end to end in about 20 minutes and regenerates every number, figure and file in this report.

## 3. Results

Mean IoU per split (primary metric):

| Method | Held-out (12) | Unseen bowties (8) | Process shift (12) | Fresh layouts (300) | Fresh bowties (100) | Fresh process shift (300) | Time (ms) |
|---|---|---|---|---|---|---|---|
| Uniform | 0.129 | 0.652 | 0.003 | 0.124 | 0.653 | 0.052 | 0.01 |
| Physics 35 | 0.320 | 0.795 | 0.082 | 0.324 | 0.794 | 0.156 | 104 |
| ML (organizer ridge) | 0.207 | 0.794 | 0.097 | 0.181 | 0.796 | 0.123 | 1.7 |
| ML + refine 5 | 0.240 | 0.762 | 0.069 | 0.234 | 0.761 | 0.104 | 16 |
| Physics 35 level 2.2 | 0.699 | 0.951 | **0.285** | 0.694 | 0.951 | **0.386** | 101 |
| Developed-pattern optimizer | 0.970 | **0.996** | 0.255 | **0.975** | **0.996** | 0.318 | 295 |
| **CNN** | 0.972 | 0.986 | 0.220 | 0.968 | 0.986 | 0.314 | 12 |
| CNN + refine 5 | **0.976** | 0.993 | 0.221 | 0.974 | 0.992 | 0.316 | 29 |
| CNN robust | 0.944 | 0.984 | 0.235 | 0.925 | 0.984 | 0.350 | 12 |

The first three splits are the public benchmark. The fresh splits (seeds 400 to 499; shifted process gain 0.91, core 1.28 nm, drift (1, 1) px) were scored once, after the method was frozen.

- **Nominal fidelity.** The CNN and the optimizer print every nominal layout (0 undefined contours in 420 layouts); the baseline prints nothing on 85 of 300 fresh layouts. The standard error of the CNN's fresh-layout mean is 0.0025.
- **Unseen geometry.** Bowties were never in the CNN's training data; it scores 0.986 on both bowtie splits.
- **Speed.** The CNN is about 9 times faster than the 35-step baseline and 25 times faster than the optimizer of equal fidelity. Five refinement steps add 17 ms for +0.004 to +0.007 IoU.
- **Process shift without feedback.** All planners score low, and the simple level-2.2 optimizer is best. The cause is drift: a *perfect* print displaced by the drift error would score only 0.351 on the public shift and 0.422 on the fresh shift. No nominal-only dose map can correct an unknown drift.
- **Robust training.** On lines, dots and rings it trades nominal IoU (−0.03 to −0.04) for a small gain under shift (+0.015 to +0.036). Figure `process_window.png` shows the same trade-off without drift error.

**Feedback extension** (uses one test exposure on the scored tool; not comparable with the table above):

| Split | CNN, no feedback | CNN + feedback | CNN + feedback + refine 5 | Optimizer + feedback |
|---|---|---|---|---|
| Process shift (12) | 0.220 | 0.439 | 0.747 | 0.937 |
| Fresh process shift (300) | 0.314 | 0.607 | 0.869 | 0.945 |
| Fresh bowties, fresh process shift (100) | 0.742 | 0.972 | 0.985 | 0.993 |
| Time per layout (ms) | 12 | 12 | 30 | 300 |

The estimate recovered drift exactly in both cases, gain within 0.6% and core blur within 2.2%.

### Full metrics per split

Edge is the symmetric mean contour distance over layouts where it is defined. "Undefined edge" counts layouts where nothing printed.

**Held-out layouts** (12 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| Uniform | 0.129 | 0.189 | 2.45 | 6/12 | 0.292 | 0.01 |
| Physics 35 | 0.320 | 0.416 | 0.79 | 4/12 | 0.331 | 103.62 |
| ML | 0.207 | 0.252 | 0.90 | 8/12 | 0.311 | 1.70 |
| ML + refine 5 | 0.240 | 0.329 | 1.15 | 4/12 | 0.320 | 16.26 |
| Physics 35 level 2.2 | 0.699 | 0.785 | 0.38 | 1/12 | 0.516 | 101.26 |
| Developed-pattern optimizer | 0.970 | 0.984 | 0.03 | 0/12 | 0.516 | 295.01 |
| CNN | 0.972 | 0.986 | 0.02 | 0/12 | 0.498 | 11.61 |
| CNN + refine 5 | 0.976 | 0.988 | 0.02 | 0/12 | 0.500 | 28.96 |
| CNN robust | 0.944 | 0.970 | 0.08 | 0/12 | 0.554 | 11.62 |

**Unseen bowties** (8 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| Uniform | 0.652 | 0.789 | 0.97 | 0/8 | 0.219 | 0.01 |
| Physics 35 | 0.795 | 0.886 | 0.54 | 0/8 | 0.239 | 102.43 |
| ML | 0.794 | 0.885 | 0.57 | 0/8 | 0.296 | 1.72 |
| ML + refine 5 | 0.762 | 0.865 | 0.62 | 0/8 | 0.236 | 16.45 |
| Physics 35 level 2.2 | 0.951 | 0.975 | 0.13 | 0/8 | 0.375 | 101.26 |
| Developed-pattern optimizer | 0.996 | 0.998 | 0.01 | 0/8 | 0.406 | 293.62 |
| CNN | 0.986 | 0.993 | 0.03 | 0/8 | 0.317 | 12.00 |
| CNN + refine 5 | 0.993 | 0.997 | 0.01 | 0/8 | 0.321 | 29.76 |
| CNN robust | 0.984 | 0.992 | 0.03 | 0/8 | 0.326 | 11.81 |

**Process shift** (12 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| Uniform | 0.003 | 0.005 | 4.67 | 10/12 | 0.292 | 0.01 |
| Physics 35 | 0.082 | 0.127 | 1.94 | 6/12 | 0.331 | 105.52 |
| ML | 0.097 | 0.148 | 1.49 | 8/12 | 0.311 | 1.76 |
| ML + refine 5 | 0.069 | 0.105 | 2.23 | 8/12 | 0.320 | 16.64 |
| Physics 35 level 2.2 | 0.285 | 0.395 | 1.53 | 2/12 | 0.516 | 102.82 |
| Developed-pattern optimizer | 0.255 | 0.364 | 0.97 | 4/12 | 0.516 | 298.03 |
| CNN | 0.220 | 0.315 | 1.00 | 5/12 | 0.498 | 12.28 |
| CNN + refine 5 | 0.221 | 0.317 | 0.98 | 5/12 | 0.500 | 29.55 |
| CNN robust | 0.235 | 0.333 | 1.50 | 4/12 | 0.554 | 12.32 |

**Fresh layouts** (300 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| Uniform | 0.124 | 0.180 | 1.54 | 169/300 | 0.269 | 0.01 |
| Physics 35 | 0.324 | 0.422 | 1.29 | 85/300 | 0.307 | 103.61 |
| ML | 0.181 | 0.227 | 1.49 | 180/300 | 0.283 | 1.72 |
| ML + refine 5 | 0.234 | 0.313 | 1.61 | 110/300 | 0.296 | 16.45 |
| Physics 35 level 2.2 | 0.694 | 0.774 | 0.48 | 17/300 | 0.479 | 101.53 |
| Developed-pattern optimizer | 0.975 | 0.987 | 0.03 | 0/300 | 0.486 | 294.57 |
| CNN | 0.968 | 0.983 | 0.04 | 0/300 | 0.474 | 11.77 |
| CNN + refine 5 | 0.974 | 0.986 | 0.03 | 0/300 | 0.475 | 29.21 |
| CNN robust | 0.925 | 0.958 | 0.12 | 0/300 | 0.540 | 11.57 |

**Fresh bowties** (100 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| Uniform | 0.653 | 0.790 | 0.97 | 0/100 | 0.220 | 0.01 |
| Physics 35 | 0.794 | 0.885 | 0.55 | 0/100 | 0.239 | 111.71 |
| ML | 0.796 | 0.886 | 0.57 | 0/100 | 0.296 | 1.87 |
| ML + refine 5 | 0.761 | 0.865 | 0.62 | 0/100 | 0.237 | 17.75 |
| Physics 35 level 2.2 | 0.951 | 0.975 | 0.13 | 0/100 | 0.375 | 108.38 |
| Developed-pattern optimizer | 0.996 | 0.998 | 0.01 | 0/100 | 0.406 | 313.97 |
| CNN | 0.986 | 0.993 | 0.03 | 0/100 | 0.318 | 12.68 |
| CNN + refine 5 | 0.992 | 0.996 | 0.01 | 0/100 | 0.321 | 31.21 |
| CNN robust | 0.984 | 0.992 | 0.03 | 0/100 | 0.326 | 12.53 |

**Fresh process shift** (300 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| Uniform | 0.052 | 0.078 | 1.96 | 244/300 | 0.269 | 0.01 |
| Physics 35 | 0.156 | 0.223 | 1.51 | 150/300 | 0.307 | 106.62 |
| ML | 0.123 | 0.163 | 1.62 | 211/300 | 0.283 | 1.78 |
| ML + refine 5 | 0.104 | 0.150 | 2.31 | 173/300 | 0.296 | 16.97 |
| Physics 35 level 2.2 | 0.386 | 0.505 | 0.93 | 53/300 | 0.479 | 104.72 |
| Developed-pattern optimizer | 0.318 | 0.422 | 1.12 | 69/300 | 0.486 | 302.13 |
| CNN | 0.314 | 0.421 | 1.23 | 60/300 | 0.474 | 11.97 |
| CNN + refine 5 | 0.316 | 0.422 | 1.09 | 67/300 | 0.475 | 29.86 |
| CNN robust | 0.350 | 0.464 | 0.98 | 51/300 | 0.540 | 11.99 |

**Process shift (feedback)** (12 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| CNN, no feedback | 0.220 | 0.315 | 1.00 | 5/12 | 0.498 | 11.27 |
| CNN + feedback | 0.439 | 0.504 | 0.64 | 4/12 | 0.541 | 11.83 |
| CNN + feedback + refine 5 | 0.747 | 0.811 | 0.24 | 1/12 | 0.695 | 30.10 |
| Optimizer + feedback | 0.937 | 0.967 | 0.09 | 0/12 | 0.639 | 300.14 |

**Fresh process shift (feedback)** (300 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| CNN, no feedback | 0.314 | 0.421 | 1.23 | 60/300 | 0.474 | 11.78 |
| CNN + feedback | 0.607 | 0.686 | 0.62 | 26/300 | 0.504 | 11.89 |
| CNN + feedback + refine 5 | 0.869 | 0.920 | 0.14 | 0/300 | 0.635 | 30.01 |
| Optimizer + feedback | 0.945 | 0.970 | 0.08 | 0/300 | 0.566 | 299.84 |

**Fresh bowties, fresh process shift (feedback)** (100 layouts)

| Method | IoU | Dice | Edge (nm) | Undefined edge | Mean dose | Time (ms) |
|---|---|---|---|---|---|---|
| CNN, no feedback | 0.742 | 0.852 | 0.69 | 0/100 | 0.318 | 12.42 |
| CNN + feedback | 0.972 | 0.986 | 0.06 | 0/100 | 0.343 | 12.54 |
| CNN + feedback + refine 5 | 0.985 | 0.992 | 0.03 | 0/100 | 0.428 | 31.56 |
| Optimizer + feedback | 0.993 | 0.997 | 0.01 | 0/100 | 0.447 | 319.91 |

Per-layout rows are in `results/benchmark_cquerrey.csv` (same fields as the reference CSV).

## 4. Failure analysis

Figures: `results/figures/method_comparison.png`, `results/figures/failure_cases.png` (target, planned dose, developed pattern, signed error map: blue = missed, red = unintended exposure).

1. **Baseline on small features.** For 1.7 nm dots (validation dots 306) the baseline keeps all dose inside the outline, peak exposure reaches only 0.85 of threshold, and nothing prints (81 pixels missed). The optimizer and the CNN place dose slightly outside the outline and print it exactly.
2. **CNN at nominal.** Its worst layouts are small dots and thin rings cut by the field edge (fresh dots 434: IoU 0.772; validation dots 305: 0.911, 18 pixels missed, 2 unintended). Errors are missed pixels on partial features at the boundary. By family on fresh layouts: lines 0.997, dots 0.970, rings 0.935.
3. **Process shift without feedback.** For validation lines 301 on a self-made shifted tool, the print is displaced by one pixel: 212 pixels missed on one edge, 177 unintended on the other, IoU 0.653. With feedback the same layout scores 0.989.
4. **Hybrid under a large blur shift.** With feedback, CNN + 5 refinement steps trails the optimizer (0.747 against 0.937 on the public shift; worst fresh layout 0.133). Five steps are too few when the blur differs by 16 to 23% from the process the CNN was trained on. More steps, or a CNN conditioned on process parameters, would be the next step.
5. **Digital twin.** The CNN leaves a near-zero background dose that falls below the minimum dwell (5,356 points skipped) and a small stray dose on a few field-border pixels.

## 5. Data use

- **Training.** The CNNs use 900 procedurally generated layouts (seeds 1000 to 1299 of lines, dots and rings) and no labels. The organizer ridge model is unchanged (seeds 0 to 11).
- **Tuning.** All choices (exposure level, optimizer settings, network size, training schedule, feedback design) were made on validation seeds 300 to 307, validation bowties 300 to 303 and three self-made shifted processes.
- **Disclosure.** The public baseline scores were viewed during development by running the organizer notebook, and the public shifted values are visible in it. No method was tuned on the public test seeds or the public shifted process. The robust range was fixed from physical reasoning before any shifted-process scoring.
- **Fresh evaluation.** Because public scores had been seen, a fresh evaluation is reported: 300 layouts and 100 bowties with new seeds and a new shifted process, defined before the single final run.

## 6. v2.0 digital-twin extension

Kept separate from the benchmark. Files are in `results/v2_cquerrey/`; figure `results/figures/digital_twin.png`.

- **Workflow.** The CNN dose for a bowtie (seed 300) is exported to JSON (`cnn_dose_forward.json`), reloaded, run through the v2 forward workflow (identical developed pattern after reload), converted to a virtual recipe (`virtual_recipe.json`, `virtual_recipe.csv`) and executed on the virtual writer (`drive.json`).
- **Instrument assumptions (engine defaults).** Beam current 10 pA, dwell tick 0.01 µs, dwell limits 0.01 to 100 µs, settling 0.1 µs per point, serpentine scan, beam blanked during moves, reference threshold dose 300 µC/cm².

| Quantity | Value |
|---|---|
| Planned IoU / Dice | 0.9865 / 0.9932 |
| Executed IoU / Dice | 0.9853 / 0.9926 |
| Dose RMSE, planned vs delivered | 0.0179 (normalized units) |
| Beam points | 1,044 |
| Skipped points (below minimum dwell) | 5,356 |
| Clipped points | 0 |
| Estimated execution time | 257.1 µs |

- **Limitations.** The v2 engine adds the probe width to the core blur; `probe_fwhm_nm` was set to its minimum (0.05 nm) so the effective core (1.1002 nm) matches the benchmark. The target was passed in explicitly because the v2 engine uses a different layout generator. With these settings full dose corresponds to 0.3 µs, so the dwell tick allows only 30 dose levels; this quantization is the source of the dose RMSE. All recipes are synthetic and are not hardware commands.

## 7. Limits of the study

- The simulator is a reduced model: two-Gaussian blur, integer drift, scalar gain and a hard threshold, with no resist chemistry, thickness or charging. A better score here does not show that a dose map works on a real writer.
- The feedback step assumes a noise-free binary image, integer-pixel drift and an unchanged halo.
- The CNN is specific to the nominal process it was trained on.
