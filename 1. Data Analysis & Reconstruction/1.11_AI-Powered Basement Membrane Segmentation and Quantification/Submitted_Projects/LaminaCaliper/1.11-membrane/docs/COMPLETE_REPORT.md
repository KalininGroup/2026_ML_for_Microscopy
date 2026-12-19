# Task 1.11: basement membrane in lung TEM. Report

All numbers are taken from files in `results/`. Figures with legends are in `figures/FIGURES.md`.

## 1. What the challenge asks
1. Detect basement membranes reliably.
2. Segment them at pixel level.
3. Quantify their thickness and continuity.
4. Identify interruptions and structural irregularities.
5. Possibly discover morphological patterns not described before.

## 2. What we can do today

### Final status (December 2026)

| Objective | Status | Achievement |
|---|---|---|
| Automatic detection | Partly achieved | U-Net centreline, mean F1 0.721 at 50 nm in cross-validation; held-out F1 0.64, 0.93, 0.58 |
| Pixel-level segmentation | Prototype | Region reconstructed between the measured dark boundaries |
| Thickness | Partly achieved | Inter-boundary separation in nm (not shown equivalent to anatomical thickness) |
| Continuity | Partly achieved | Unreadable stretches identified and flagged |
| Interruptions | Partly achieved | Finds 38-68% of simulated 500 nm gaps, flags 8-12% of intact stretches |
| Irregularities | Achieved | Local widening and narrowing relative to the same membrane |
| New patterns | Exploratory | No new biological pattern established |

### Early status (historical, kept for the record; superseded by the table above)


| # | Status | Number | Source |
|---|---|---|---|
| 1 Detect | failed | Detector v1: 94.0% of detected length false; v2: 95.3% (3.38 nm synthetic image). Not run on real images. | `detector_synth_summary.csv` |
| 2 Segment | not started | No segmentation without the doctor's mask. Dice on real images: not measured. | — |
| 3 Thickness | partly | SEPARATION (distance between the two dark lines), median 117.4 nm at 3.38 nm pixels (95% CI 113.2–121.0, n = 598) and 134.7 nm at 5.51 nm pixels (95% CI 129.1–140.5, n = 574). The value depends on pixel size, so it is reported per group. | `separation_ruleb.csv`, `downsample_check.txt` |
| 3 Continuity | partly | 75% (3.38 nm) and 72% (5.51 nm) of points are readable. On synthetic data, 2.0–6.7% of continuous points read as interrupted, so most real interruptions are probably method failures. | `separation_ruleb.csv`, `figure_numbers.txt` (FIG03) |
| 4 Interruptions | partly | All 6 of 6 synthetic gaps (50–500 nm) found. On real data a gap cannot yet be told apart from a method failure. | `figure_numbers.txt` (FIG03) |
| 4 Irregularity | partly | 10–90% spread of SEPARATION: 67–186 nm (3.38 nm) and 81–216 nm (5.51 nm). This spread includes measurement error. | `separation_ruleb.csv` |
| 5 New patterns | partly | In 8 of the 9 masked images: two dark lines with a brighter band between them. Dark-line width median 28.5 nm (3.38 nm) and 41.4 nm (5.51 nm). What the lines are is not settled. | `profile_all.csv`, `separation_ruleb.csv` |

Per image, rule (b), share readable and median SEPARATION in nm:

| | 17 | 26 | 44 | 46 | 11 | 28 | 38 | 39 | 05 | SEM 0031 |
|---|---|---|---|---|---|---|---|---|---|---|
| readable | 76% | 76% | 78% | 69% | 76% | 61% | 75% | 75% | 22% | 0% |
| median | 112.2 | 116.0 | 118.5 | 126.6 | 125.2 | 167.2 | 125.8 | 141.7 | 216.6 | — |

The first four images have 3.38 nm pixels and the next four 5.51 nm. Image 05 (15.61 nm) and the SBF-SEM image (7 nm) are not usable.

## 3. Method
1. The doctor's mask is used only to place points: it is reduced to a centre line, and 200 points are taken per image.
2. At each point the local direction is estimated, and a profile is taken across it: ±300 nm, at the image's own (native) pixel size.
3. The profile is flipped so that its brighter side is on the left, then put on a 1 nm grid.
4. Noise σ is measured from raw pixels: 1.4826 × MAD (median absolute deviation) of second differences, divided by √6.
5. A lightly smoothed copy is used only to locate the dark lines.
6. Rule (b): on each side, take the nearest dark minimum 10–150 nm from the centre that is deeper than 3σ.
7. A Gaussian is fitted to each dark line on the raw profile. The fit gives position ± error, depth and width (FWHM).
8. SEPARATION = right position − left position. Its error comes from the two fit errors.
9. A point is readable if both lines are found, both fits converge, and both depths exceed 3σ.
10. Otherwise the point is an interruption, with the reason recorded. Points are never dropped.

## 4. Validation
**1-D synthetic profiles** (`synth_check.csv`, 40 nm lines, rule (b), no extra structure, true SEPARATION ≥ 100 nm):
- Bias (average error): −0.24 to +0.14 nm at 3.38 nm, −0.23 to +0.30 nm at 5.51 nm.
- Scatter of the error: ≤ 1.5 and ≤ 2.0 nm.
- Error-bar coverage (share of true errors inside the reported error bar; ideal 68%): 63–72% at 3.38 nm and 64–73% at 5.51 nm.
- With an extra dark structure outside the pair (true SEPARATION 120 nm): rule (a) is off by +69.7 nm, rule (b) by +0.5 nm (3.38 nm pixels).

**2-D synthetic image** (`synth_image_points_*.csv`, `figure_numbers.txt`):
- Median error +0.1 nm at 3.38 nm and +0.2 nm at 5.51 nm. The 10–90% error range is −3.0 to +2.0 nm and −1.7 to +5.1 nm.
- 6 of 6 gaps found at both pixel sizes.
- False interruptions: 6.7% and 2.0%.
- Error-bar coverage is 53% and 54%, below the ideal 68%. With grainy texture, the error bars are too small.

## 5. What failed

| attempt | px | membrane found | false share of detected length | Dice (synthetic) |
|---|---|---|---|---|
| detector v1, score per point | 3.38 | 100.0% | 94.0% (237.2 of 252.4 µm) | 0.050 |
| detector v1 | 5.51 | 90.0% | 57.8% (12.3 of 21.2 µm) | 0.303 |
| detector v2, 200 nm along-line average | 3.38 | 97.0% | 95.3% (350.2 of 367.4 µm) | 0.042 |
| detector v2 | 5.51 | 94.2% | 95.7% (293.6 of 306.8 µm) | 0.042 |

Pass rule, set before testing: at least 80% found and at most 20% false. Both versions failed.

Why: tissue-like texture produces two dark lines with a brighter gap almost everywhere, so a score computed at single points cannot tell the membrane from look-alikes.

Also failed:
- **Image 05:** 22% readable, and its value moves when the search window changes.
- **SBF-SEM:** 0% readable; noise is about 5 times the TEM noise.
- **Pooled fit for 05 and SEM:** no pair of lines found (`pooled_fit.csv`).

## 6. Limits: do not overclaim
1. **SEPARATION is not membrane thickness.** It is the distance between two dark lines. Whether those lines are cell membranes or lamina densa (the dense layer of the membrane) is not settled.
2. **SEPARATION depends on pixel size.** The 3.38 nm images shrunk to 5.51 nm pixels move from 117.4 to 145.4 nm. Do not pool the pixel-size groups, and do not compare them with kidney values (about 230 nm) as if they were the same quantity.
3. **The interruption rate is an upper limit for real gaps.** 25–28% of real points are interrupted, against 2.0–6.7% false interruptions on synthetic data.
4. **The error bars and CIs are too narrow.**
   - On the 2-D synthetic image, error-bar coverage is 53–54%, not 68%.
   - The bootstrap CIs treat neighbouring points as independent.
   - Only 4 images per pixel group, so differences between images are not tested.

## 7. How to reproduce
They are in `experiments/` and `archive/`; see `experiments/README.md` for how to run them.

| script | what it needs | what it writes | run time |
|---|---|---|---|
| `profile_check.py` | `data/NOMAD/TEM_nxs_files/` image 05 | `profile_check*` | not measured |
| `profile_views.py` | `profile_check.py` | `straightened*`, `crop_*`, `crops_index.csv` | not measured |
| `profile_all.py` | 9 TEM + 1 SEM `.nxs` | `profile_all.csv`, `narrow_vs_wide.png`, `sem_straightened*` | not measured |
| `separation.py b` (or `a2`) | `.nxs` files | `separation_ruleb.*` (or `_rulea_v2.*`) | not measured |
| `synth_check.py` | `separation.py` | `synth_check.csv`, `synth_bias_w8/w40.png` | not measured |
| `synth_examples.py` | `synth_check.py` | `synth_examples.png` | not measured |
| `compare_pooled.py` | `separation_*.csv`, `.nxs` | `pooled_fit.csv`, `fwhm_hist.png` | not measured |
| `sens_window.py` | `.nxs` | `sens_window_*.csv` | not measured |
| `disagree_check.py` | `separation_*.csv`, `.nxs` | `disagree_01..12.png` | not measured |
| `match_check.py` | `separation_ruleb.csv` | console output only | not measured |
| `downsample_check.py` | `.nxs` | `downsample_check.txt` | not measured |
| `synth_image.py` | `separation.py` | `synth_image*`, `synth_mask_*.npy` | not measured |
| `detector.py` | none (library) | none | — |
| `detector_synth.py` (or `v2`) | `synth_image_*.npy`, `detector.py` | `detector_synth*.png`, `detector_synth_summary.csv` | v1: 110 s / 17 s; v2: 68 s / 10 s (3.38 / 5.51 nm) |
| `fig_04_thickness.py` | `separation_ruleb.csv` | `figures_final/04_thickness.png` | not measured |
| `fig_final.py 01`…`06` | results files above | `figures_final/0N_*.png`, `figure_numbers.txt` | not measured |

## 8. Data provenance
- **Source:** NOMAD upload (listed there as challenge 1.12; our task is 1.11) "AI-Powered Basement Membrane Segmentation and Quantification" (Charité – Universitätsmedizin Berlin; contact Sara Timm). NOMAD project ID: not found in the downloaded files. Licence: not stated in the downloaded files.
- **Images used:**
  - TEM with mask: 05, 11, 17, 26, 28, 38, 39, 44, 46 (`Os80_IIb_NN_Basallamina.nxs`; 28 is spelled `Basallmina`). The mask was taken from these files and the image from the clean `Os80_IIb_NN.nxs`.
  - SBF-SEM: `03_Image_sequence_sorted_Hackathon0031_Basalamina.nxs`.
- **Pixel size, read from the axes of each file:**
  - 05: 15.61 nm.
  - 11, 28, 38, 39: 5.51 nm.
  - 17, 26, 44, 46: 3.38 nm.
  - SBF-SEM: 7 nm.
  - The data README states 15.61 nm for all TEM images. That is wrong for 8 of the 9.
- **Ink trace:** the clean `.nxs` files are pixel-identical to the original `.TIF` files (checked on 05, 38 and 46).

## 9. Detector v3, final attempt (2026-12-15): FAILED at the phase-2 gate

**Run.** `detector_v3.py features | phase1 | phase2`.
- Split fixed in the script before any result: TRAIN 11, 17, 26, 28, 38; TEST 39, 44, 46.
- Excluded: image 05, because the signature is not visible at 15.61 nm (22% readable); SBF-SEM 0031, because 0 of 200 profiles were readable.
- Detection runs on images resampled to 5.51 nm.
- 12 named features per pixel. Model choice is leave-one-TRAIN-image-out.
- Frozen to `results/detector_frozen.json` at 2026-12-15 21:26, before phase 2.

**Verdict: fails.**
- Train CV: no threshold reached ≤ 30% false; the lowest was 85.8% false, at 78.6% found and Dice/ceiling 0.11 (tree, threshold 0.6).
- Synthetic: 95.3% false (3.38 nm resampled to 5.51) and 93.6% false (5.51 nm native).
- The gate was false ≤ 50%, so **the TEST images were not opened**. There is no TEST Dice, no false-alarm audit and no `07_detector.png`.
- Full trade-off: `results/detector_v3_tradeoff.csv`.

**Labels.** Positive: within 20 nm of the doctor's mask centre line (1383 points). Negative: more than 300 nm from the mask (87 546 points, ≥ 50 nm apart). The negatives contain label noise: the doctor annotated only about 21 segments per image and did not mark every membrane present.

**Ceiling and band, so nobody thinks we tuned on TEST.**
- The ceiling uses each image's own mask-measured SEPARATION, because it describes the doctor's brush, not the detector.
- The detector's band radius comes only from its own measured separation (feature 2), never from `separation_ruleb.csv`.
- Ceiling on TRAIN: 0.76 / 0.60 / 0.85 / 0.90 / 0.76 (images 11 / 17 / 26 / 28 / 38).

**Deviations decided before results.**
- scikit-learn is not installed, so both models are written in numpy.
- Line width is the half-depth width on the smoothed profile, not a Gaussian fit.
- "Separation varies < 40 nm" = interquartile range < 40 nm.

**Logistic coefficients** (standardised features, ordered by |coef|):
```
bg_median -0.505 | score_best +0.402 | score_cross45 +0.277 | curvature_per_nm -0.210
sep_nm +0.204 | centre_minus_bg_sigma -0.187 | asym_abs_log +0.183 | run_length_nm +0.138
line_width_nm -0.137 | sep_sd_run_nm -0.117 | dir_turn_deg_200nm -0.049 | texture_sd_100nm +0.036
```
**Depth-4 tree** (chosen model): the first three splits are all on `bg_median`. Pixels darker than about 92 or brighter than about 181 grey levels get P(membrane) ≈ 0. The full tree text is in `results/detector_v3_models.txt`.

**Why it failed: 10 lines.**
1. The feature that separated the classes best is the local background brightness (`bg_median`, coefficient −0.505), not the two-line signature.
2. The model learned where a membrane cannot be: empty air space (bright) and nuclei or dense cytoplasm (dark).
3. It did not learn what a membrane is. Inside the medium-grey tissue, nothing separates a membrane from its surroundings.
4. The two-line score is second (+0.402), but on its own it cannot separate the classes (v1, v2).
5. `score_cross45` is positive (+0.277), not negative, so "lines cross here" did not mark false alarms.
6. The continuity features (run length +0.138, separation stability −0.117, direction turn −0.049) carry little weight. Ridges in texture are as long and as smooth as the membrane's at this scale.
7. Best TRAIN trade-off: 78.6% found at 85.8% false (tree); logistic 85.7% found at 88.1% false. Dice/ceiling is at most 0.11.
8. Part of the "false" length may be real membrane the doctor did not mark. This was not measured, because the phase-4 audit was tied to TEST.
9. A next attempt would need context larger than 300 nm: which compartments lie on each side (air space, capillary lumen, cell) over micrometres, which is what foundation models such as DINOv2 or SAM supply.
10. It would also need complete labels on at least a few images, so that "false" can be measured rather than assumed.

## 10. False-alarm audit of v3 on TRAIN (2026-12-15)

**Run.** `audit_v3.py`: the frozen v3 detector (tree, threshold 0.6) on TRAIN images 11, 17, 26, 28 and 38. TEST stays closed.
- The model was fitted on these same images, so this audit is in-sample.
- **Pieces.** The kept detections formed only 16 networks, the largest 933 µm long, so a 2 µm crop of "the longest piece" would be arbitrary. Each network was cut at branch points, and the 20 longest unbranched segments that lie more than 100 nm from the mask over more than 80% of their length were taken. They are 617–2502 nm long: 16 from image 28 and 4 from image 11.
- Five crops (9, 11, 13, 15, 16) show the same spot. They are parallel segments crossing one stretch of plain cytoplasm.

**Counts.**
- **(1)** genuine unmarked basement membrane: **0**.
- **(2)** unrelated boundary or texture ridge: **19**.
  - 7 trace the edge of a large, dark, uniform object (probably a red blood cell): 1, 2, 3, 4, 7, 14, 17.
  - 12 are straight lines through plain grey texture with no visible structure: 5, 6, 8, 9, 10, 11, 13, 15, 16, 18, 19, 20.
- **(3)** cannot tell: **1** (crop 12, a layered bright band about 200 nm from the doctor's mask).

**This is a judgement by eye, not a measurement; I (Claude) made it, not a pathologist.**

**Verdict:** among the 20 longest false segments, none looks like membrane the doctor missed. So the high false share of v3 is mostly the detector's error, not missing mask. This covers only the 20 longest of 26 024 false segments (1675 µm). Index: `results/false_alarms_index.csv`.

## 11. Detector v4: context features (2026-12-15). FAILED both gates; hard stop, no v5

**Run.** `detector_v4.py ctx | phase1 | phase2`.
- Features: the 12 v3 features plus 10 context features, computed on half-disks 1–3 µm on each side of the line:
  - brightness of each side and their contrast;
  - air fraction of the bright side at 1, 2 and 3 µm;
  - red-cell fraction of the dark side;
  - distance to a large bright region;
  - texture ratio of the two sides;
  - growth of the air fraction from 1 to 3 µm.
- Same split, same training points as v3, same two models, same threshold rule A and same pass rule.
- New gates: false ≤ 50% and band area ≤ 5% of the image.
- Frozen to `results/detector_v4_frozen.json`. Full trade-off: `results/detector_v4_tradeoff.csv`.

**Real evidence (leave-one-image-out on the five real TRAIN images): FAIL.**
- Chosen point (logistic, threshold 0.7): found 58.7%, false 86.8%, Dice/ceiling 0.12, band area 33.5% of the image, 141 components.
- Lowest false share at any threshold: 77.2% (tree, 0.85), with found 33.4% and area 14.8%.
- Area ≤ 5% is reached only at logistic ≥ 0.95, where found is ≤ 9%.
- Both gates failed, so TEST was not opened.

**Sanity check only (synthetic v2, not evidence).** A synthetic image built to contain the features we invented is a sanity check that the code computes what we think, NOT evidence that the features work.
- Result on synthetic v2: found 38.1%, false 96.0% (192 of 200 µm), area 6.0%, 12 components.
- False length by source:
  - large dark cells: 0 µm;
  - context-free line pairs: 0 µm;
  - edges of red cells inside the capillary: 32 µm;
  - other texture: 160 µm.
- So the code rejects the two distractor types the audit found. It still fires on texture.

**Changes from the spec, decided on TRAIN before phase 1.**
- Feature 17 (red cell): pixels darker than median − 1σ AND with a 200 nm-window SD < 1σ, in a connected region > 1 µm². The region-level SD rule as first specified gave 0 on every TRAIN image: the dark pixels merge into one region covering about 46% of image 28, with SD 39.
- Context features use a 4×-binned image (22 nm pixels).
- Synthetic v2 uses a 16 µm field and is rendered at 5.51 nm only. Its airspace has an irregular polygon outline, an artefact of how the region was defined.
- Phase 1 took 27 min. That is over the 20-minute limit; I estimated 16 min and did not ask.

**Failure note: 10 lines.**
1. Highest-ranked feature: `air_frac_1um` (−2.94), with `air_frac_2um` +0.96 and `air_frac_3um` +0.66. The model favours points where bright empty space is absent within 1 µm but present at 2–3 µm.
2. Context features ranked above local ones: 8 of the top 9 coefficients are context, plus `bg_median` (−0.94). The two-line score fell to 14th (+0.16).
3. So context carries the information the model can use, and the two-line signature adds little once context is known.
4. Best point reached on TRAIN: 77.2% false at 33.4% found (v3: 85.8% at 78.6%). The improvement is real but far from the 50% gate.
5. Area stays above 5% at every usable threshold. The model still marks broad zones ("near air, not in air"), not lines.
6. The by-eye audit found no unmarked membrane among v3's top false alarms, so the label noise does not explain the gap.
7. The red-cell feature (−0.29) and the line-pair rejection work as designed on synthetic data, but plain texture next to air is still accepted.
8. Hand-made features at points cannot describe the shape of the barrier: a thin, continuous layer that follows the air boundary over micrometres.
9. A different approach would need to segment the compartments first and then look for the membrane along their shared boundary, for example with a pretrained foundation model (DINOv2, SAM) or a network trained on many fully annotated images. That is outside this hackathon's scope.
10. Our measurement (SEPARATION along a given mask) stands. Detection without a mask remains unsolved here.

## 12. Detector v5: trained models. Set-up and deviations, written before the run (2026-12-16)

**Two rules on record.**
- Hand-made detectors v1–v4: false length ≤ 30% and Dice ≥ 0.5 × ceiling. All four failed.
- v5 criteria, in `results/detector_v5_criteria.json`, written before training:
  - **PRIMARY:** the median SEPARATION along the predicted mask (rule b, native pixels) agrees with the median along the doctor's mask within 15 nm, and their bootstrap CIs overlap, on ≥ 2 of 3 TEST images.
  - **SECONDARY:** Dice ≥ 0.40 and Dice/ceiling ≥ 0.55. **SUPERSEDED (2026-12-16, P2) by SECONDARY_v2** (mean centreline F1@50 over the 3 TEST images ≥ 0.50 AND area_ratio ≤ 3 on every TEST image; `results/p2_metric/p2_metric_criteria.json`). Reason: P1 showed the 0.79 ceiling belongs to band detectors only, so raw Dice and F1@50 are reported instead.
  - **SANITY:** band area ≤ 10%.

**Labels.** Brush mask = positive, everything else = negative. The negatives may contain membrane the doctor did not mark. The 20-crop audit found 0 of 20 such cases, which is reassuring but covers only 20 of 26 024 segments.

**Deviations from the spec, with reasons, decided before any v5 result.**
1. **RF pixel sampling:** 200 000 pixels per image, 25% of them positive, instead of uniform sampling. With 1.5% positives, uniform sampling would give about 3000 positive pixels per image.
2. **RF threshold:** chosen per held-out TRAIN image from 0.5–0.95; the frozen threshold is the median of the five.
3. **RF time-cap rule:** if less than 15 min is left, the remaining folds are skipped. If less than 12 min is left before the final fit, RF stops without TEST.
4. **U-Net held-out image:** TRAIN 38, the only one held out, chosen because its ceiling (0.76) is the TRAIN median. No full leave-one-out (time). The final model is trained on the other 4 images and is not retrained on all 5.
5. **U-Net pos_weight:** taken from the positive share inside the sampled patches, not the whole-image 1.5%. Half the patches are centred on the mask, so the whole-image imbalance would overweight positives about tenfold.
6. **Primary endpoint per image:** an image counts as agreeing only if both conditions hold, |difference| ≤ 15 nm AND the CIs overlap.
7. **Sanity gate:** checked on every TEST image (maximum area ≤ 10%).
8. **TEST opened once per method.** RF and U-Net each open it once, after writing their own entry in `detector_v5_frozen.json`.
9. **Clean-up after thresholding:** components whose centre line is under 500 nm are removed, for both methods.
10. **Shared code:** the U-Net script imports helpers (endpoint, figure, reports) from `detector_v5_rf.py`.
11. **Figure 7:** panels A and B use TEST image 39, fixed before results. They show the U-Net if it produced TEST results, otherwise the RF.

<!-- v5-auto-start -->
## 13. Detector v5: trained models (automatic, written by the scripts)

**RF, development (held-out TRAIN):** 11 Dice 0.21 (frac 0.28), area 4.6%, SEP 126 vs 125 nm; 17 Dice 0.07 (frac 0.12), area 6.4%, SEP 81 vs 112 nm; 26 Dice 0.36 (frac 0.42), area 8.1%, SEP 117 vs 116 nm; 28 Dice 0.35 (frac 0.39), area 8.2%, SEP 137 vs 167 nm; 38 Dice 0.14 (frac 0.18), area 4.7%, SEP 162 vs 126 nm.
**RF, TEST (opened once):** 39 Dice 0.10 (frac 0.14), area 19.1%, SEP 146 [136-149] vs doctor 142 [132-151]; 44 Dice 0.26 (frac 0.32), area 7.3%, SEP 119 [105-130] vs doctor 118 [106-130]; 46 Dice 0.30 (frac 0.36), area 8.5%, SEP 120 [111-136] vs doctor 127 [116-138].
Verdict RF: PRIMARY PASS (3 of 3 images agree), SECONDARY FAIL (mean Dice 0.22, Dice/ceiling 0.27), SANITY FAIL (max area 19.1%).
**U-Net, TEST (opened once):** 39 Dice 0.19 (frac 0.27), area 0.4%, SEP 146 [135-156] vs doctor 142 [132-151]; 44 Dice 0.56 (frac 0.67), area 2.3%, SEP 132 [124-138] vs doctor 118 [106-130]; 46 Dice 0.15 (frac 0.18), area 0.4%, SEP 107 [99-114] vs doctor 127 [116-137].
Verdict U-Net: PRIMARY PASS (2 of 3 images agree), SECONDARY FAIL (mean Dice 0.30, Dice/ceiling 0.38), SANITY PASS (max area 2.3%).

Numbers: `results/detector_v5_results.csv`; verdicts: `results/detector_v5_outcome.json`; criteria (written before training): `results/detector_v5_criteria.json`.
<!-- v5-auto-end -->

## 14. P1 diagnostics (2026-12-16, `p1_diagnostics.py`, seed 0, 50 s, no training)
- **Run:** intensity stats of 8 masked images; frozen v5 U-Net on held-out TRAIN 38 at 8 thresholds; 38 under 4 synthetic intensity changes, with and without histogram matching to the TRAIN-fit histogram; two Dice ceilings. TEST images only described, nothing chosen from them.
- **Brightness is not the cause:** TEM 46 median grey 175 (TRAIN 148–175); the v5 input normalisation (median, noise σ) already absorbs ×0.7, ×0.6 contrast and gamma 0.67/1.5 (Dice 0.60 → 0.56–0.60). Histogram matching HURTS (0.60 → 0.32). The Console hypothesis M1 is not supported; intensity-only augmentation (Console S1) is weakly motivated.
- **Calibration on 38:** Dice rises from 0.38 (thr 0.3) to 0.60 (thr 0.9); the model over-predicts width, so a high threshold is right on 38.
- **Pixel size:** the U-Net trains and predicts at 5.51 nm (3.38 nm images are downsampled).
- **Ceiling corrected:** the old ceiling (band of SEPARATION width, mean 0.78) is a ceiling for band detectors only. A band of the brush's own width along the doctor's centre line gives 0.88–0.98. Dice/ceiling in sections 12–13 is therefore flattering; report raw Dice.
- **Verdict:** works as a diagnostic. TEM 46 failure remains unexplained (M3 "looks different" is the leading candidate). Files: `results/p1_diag/`.

## 15. P2: tolerance-based centreline metric; re-score of the frozen v5 (2026-12-16, `metric_v2.py`, `rescore_v5_p2.py`, seed 0, ~1 min)
- **Run:** criteria written first (`p2_metric_criteria.json`), then a synthetic self-test (shifted, gapped, fat, noisy, thin copies of an 84 nm sinusoidal band), then the frozen U-Net (checkpoint 3000, threshold 0.9) on held-out TRAIN 38, then the 3 stored TEST predictions. No training, no new threshold. Scored on the 5.51 nm grid with the tolerance in nm, so it is the same physical distance on every image; SEPARATION is not recomputed. TEST 39/44/46 chose nothing: no threshold, tolerance or model was selected with them. 50 nm comes from the brush width (84 nm) and the line separation (117-135 nm), not from any test result.
- **Synthetic GO/NO-GO:** G1 PASS, G2 PASS (F1@50 0.00 at 80 and 200 nm), G3 PASS (recall -18.8 points, precision 1.00), G4 PASS (precision 0.31, recall 1.00), G5 PASS (fat and thin both F1@50 1.00, Dice 0.51 vs 0.10; fat has area_ratio 2.96, so area_ratio is always reported). Note: F1 is a cliff at the tolerance (1.0 at 40 nm, 0.0 at 60 nm), Dice a slope; `p2_synthetic_checks.csv`.
- **v5 re-score** (`p2_v5_rescore.csv`; F1@50 / Dice): native 3.38 nm group, TEST: 44 0.75 / 0.56, 46 0.20 / 0.15 (mean F1@50 0.48). Native 5.51 nm group: 38 held-out TRAIN 0.76 / 0.60; TEST 39 0.25 / 0.19. Where v5 finds the membrane (38, 44) it is within 50 nm for about 75% of the line, so Dice 0.56-0.60 understated the localisation; on 39 and 46 recall is 0.13-0.17, so the metric agrees with Dice that they are mostly missed. Max TEST area_ratio 0.56 (under-detection, not fat predictions).
- **SECONDARY_v2 on v5 (descriptive, not a new experiment):** mean F1@50 over the 3 TEST images 0.40 < 0.50, area_ratio OK. Pre-registered for P3.
- **Verdict:** metric works (G1-G5 pass). v5 re-score: localisation good on 2 of 4 images, fails on 39 and 46; the failure on 46 stays unexplained. Figure: `figures_final/10_metric_v2.png`.

## 16. P3: detector v6 (2026-12-16, `detector_v6.py`, seed 1, ~2.5 h; criteria `results/p3_v6/v6_criteria.json` written before stage T0)
- **Run:** T0 grid study (TRAIN only), 5 leave-one-image-out U-Nets (v5 architecture, 3000 iterations, new scale augmentation 0.7-1.3), out-of-fold maps with 8-fold TTA, frozen DINOv2 ViT-S/14 features (14 px patch = 77 nm on the 5.51 nm grid, so context only, not fine position), logistic and MLP heads, fixed 0.9 vs coverage-matched threshold (c = 1.52% = TRAIN median mask share). All scores on the 5.51 nm grid, tolerance 50 nm; groups by native pixel size are not pooled in the figure (the gates pool the 5 TRAIN images because the task fixes them that way).
- **T0:** detection grid 5.51 nm wins (mean F1@50 0.123 vs 0.014 for 3.38 nm, two held-out images, 1500 iterations); caveat: both grids were under-trained at 1500 iterations (stage A at 3000 iterations reaches 0.43), so this is a statement about the short-training regime. `v6_grid_study.csv`.
- **Gates (TRAIN leave-one-out, mean F1@50):** baseline (single-pass out-of-fold, 0.9) 0.427; v6a (TTA) 0.442 (+0.015, T3 needs +0.05: FAIL); v6b (best head, logistic) 0.385 (T1 needs 0.477: FAIL; DINOv2 gain over v6a -0.056); T2 rule: fixed 0.413 vs coverage 0.410, a tie, fixed locked. Per group (fixed): 5.51 nm 0.51 / 0.52 / 0.39 and 3.38 nm 0.30 / 0.32 / 0.38 for baseline / v6a / v6b. `v6_train_loo.csv`.
- **TEST not opened** (T1 and T3 both fail); no TEST number exists for v6, SECONDARY_v2 and PRIMARY were not evaluated, and the P5 atlas will use v5. TEST images 39, 44 and 46 chose nothing: no grid, threshold, head, model or feature was selected with them.
- **What it shows:** on TRAIN the out-of-fold map at 0.9 over-detects on 11, 17, 26 (area_ratio 3.9, 4.6, 7.5; doctor may also have left real membrane unmarked) and under-detects on 28 (0.38), so the operating point differs per image and neither a fixed threshold nor a fixed coverage fixes it; the coverage rule assumes a similar amount of membrane per image, while the doctor's mask share on TRAIN ranges 0.9-4.0%. The P2 under-detection on TEST 39/46 was not reproduced as the dominant error on TRAIN. The effect of the scale augmentation alone was not separated (no run without it).
- **Verdict:** fails (negative result: no tested ingredient earned a +0.05 gain); why v5 fails on TEST 39 and 46 stays unexplained. Deviations: DINOv2 runs in a child process (it segfaults after sklearn is imported), the MLP head runs on MPS, stages D and E were rerun once after a CPU `randperm` hang (heads are deterministic). Figure `figures_final/11_detector_v6.png`.


## Recovery of rejected positions, v1 (2026-12-16, TRAIN only) - NEGATIVE
- Ran `app/recover_v1.py`: re-search rejected positions (runs of 1-3) in a window predicted by neighbours; control = plain interpolation. Criteria fixed first (`results/app_recover/criteria_v1.json`).
- Coverage: not measured 26/23/24/37/23% -> 19/15/13/30/16% (TEM 11/17/26/28/38); G7a fails on TEM 28. Median moves <= 3.5 nm; IQR at most 4% narrower.
- Erased-membrane test: forced search still finds "lines" at 31% (TEM 17) and 18% (TEM 38), limit 15%; the normal rule itself accepts 67% and 60% of erased positions. Arm A stays off.
- Interpolation passes coverage, median and IQR gates, so those gates cannot detect invented values. App-0.6 now warns about unmeasured stretches >= 100 nm; `core.py` unchanged. Details: `results/app_recover/report_recover_v1.md`.

## Operator repeatability (2026-12-16, TEM 17 and 38, one operator, 5 lines each)
- `operator_study_v1.py`; expert line re-measured first: 115.36 / 124.07 nm, core unchanged.
- Median 114.7 +/- 1.7 and 91.3 +/- 2.7 nm; not measured 30 +/- 4% and 14 +/- 2%; lines about 4 um. Not blind, so a lower bound.
- TEM 38 is 32.8 nm below the expert line, but on the same stretches the expert line reads 92.4 nm: the gap is WHICH membrane was measured, not how it was drawn.
- Verdict: redrawing the same stretches is repeatable; choice of stretches is a large, separate source of variation. `results/operator_study/report_operator.md`.

## Doctor's line on the comparison screen (app-1.3, 2026-12-17)
- Added the doctor's line (dashed, on by default) and the painted band (off) with the brush-size sentence; only where an annotation exists.
- Doctor and detector medians from `nm_check`, always as a pair: same stretches (0.1-6.8 nm apart) and whole lines (TEM 28: 166.8 vs 140.5). No median for filter or hybrid.
- Slide figure regenerated (old kept as `_v1`). `results/app_compare/report_app_compare.md`.

## Comparison screen for the three line finders (app-1.2, 2026-12-17)
- Three checkboxes (detector / ridge filter / hybrid) on one image with their scores: F1 0.721 (V2 0.738), F1 0.215 [0.151-0.268] against a 0.530 bar, hybrid better on 0 of 5.
- Filter pixels and hybrid coverage reproduce P3g and nm_check exactly; 1-3 s per method on TRAIN images, about 13 s on the 15.61 nm image. Upload path works (by script, not the OS file window).
- The filter draws lines all over the field and the membrane's two sides, not its middle; the network draws far fewer. `results/app_compare/report_app_compare.md`.

## Automatic membrane proposal in the app (app-1.1, 2026-12-17)
- Button proposes a centreline (P3d V1, leave-one-out model that never saw the image); editable; measured only on request. 0.5-2.1 s per image.
- Unedited proposals reproduce `nm_check` medians exactly. Valid only in part: at 5.51 nm agreement on matched stretches (0.1-6.8 nm; TEM 28 whole line 141 vs 167); at 3.38 nm random lines do as well.
- Hybrid excluded: failed its gate G14 (0 of 5). The detector also failed G13b at 3.38 nm; the screen says so. `results/app_auto/report_app_auto.md`.

## Brush width and the third line (2026-12-17)
- `brush_check_v1.py`: across the stroke the masks are 14 px (11, 17, 38, 39), 27 px (26, 28, 44, 46), 9 px (05); G12 passes. Width is a tool setting; do not re-split detector results by brush (confounded with pixel size).
- `third_line_v1.py` (user's hypothesis, stated before the test): a 3-sigma dip within 20 nm of the expert line in 53/28/12/13/15% of profiles (17/26/11/28/38), random places 52/45/19/16/25%. G11 does not fire: no third line found.
- Together: the expert's stroke is a pointer to the two-line structure; its width says nothing about thickness, and there is no evidence that it points at a middle dark line.
- Dice against brush masks partly measures the brush (perfect 13 px band: 0.94-0.98 vs 0.58-0.66). `results/brush/report_brush_and_third_line.md`.

## Mask width vs structure (2026-12-17) - G10 not fired, test weak
- `narrow_wide_v1.py`: narrow vs wide third within each TRAIN image; trough distance larger by > 20 nm on 1 of 5 (needed 3). Widths differ only 2-7 nm within an image.
- After the test: the width is a brush of 13 or 26 image pixels (9 on 05); 3.3x = 2 (brush) x 1.63 (pixel size).
- "Troughs at -50/+55 for narrow and wide" does not reproduce: the widest quarter has a flat floor (lowest at -90/+104). `profile_all.csv` and `narrow_vs_wide.png` regenerated (values at +/-70, 150 nm moved by up to 8 grey). CLAUDE.md updated (approved); see `figures/report_narrow_wide.md`.

## Figure 1: one side per centre-line piece (2026-12-17)
- Figure 1's orientation (`sens_window.py`, also `profile_all.py`) now follows `app/core.py`: majority per mask piece. Applied to all images, TEST 39/44/46 included; nothing tuned after seeing them.
- Trough distance 3.38 nm: 118 -> 116 nm; 5.51 nm: 98 -> 104 nm (gap to Figure 4 37 -> 31 nm). Depths 19.6/15.9 -> 19.1/15.1 and 8.6/11.0 -> 10.3/9.6. Averaged troughs need not equal the per-profile median.
- Figures 2, 4, 5 numbers and `separation_ruleb.csv` unchanged. Table: `figures/orientation_change.md`. Renamed 13_app_recenter.png -> 16_app_recenter.png. `verify_core` re-run: CSV identical to app_core.

## Traced length (2026-12-16/17, expert lines, TRAIN) - no minimum found
- `traced_length_v1.py`: median of every sub-stretch of 0.5-8 um; 5th-95th percentile within +/-5 nm of the whole line was not reached (TEM 17 only at 8 of 10.5 um, not informative).
- At 4 um the spread is -14/+10 nm (TEM 26) to -33/+39 nm (TEM 38).
- Control `traced_length_control_v1.py` (windows inside one piece): G9 does not fire (narrower by >30% on 1 of 5 images), so joining pieces did not create the spread.
- core-0.5 / app-1.0: side orientation now one per piece; all measured values identical; app shows the traced length. `results/traced_length/report_traced_length.md`.

## P3g: training-free detector, ridge filter + geometry (2026-12-17, `p3g_method.py`, seed 0, 6 min) - NO-GO
- 6 parameters fitted leave-one-image-out on TRAIN, 200 block bootstraps, criteria written first (`results/p3g/criteria_p3g.json`); TEST not opened.
- F1@50 0.215 (0.151-0.268) vs bar 0.530 (best U-Net 0.738); 3.38 nm: 0.237, 5.51 nm: 0.201. G8a, G8b, G8c fail; G8d, G8e pass.
- All folds chose a 13 nm scale (the two dark lines, about 55 nm either side of the expert's centre line); every bootstrap range is wider than the spread across folds.
- Verdict: fails. Post-hoc code check: one synthetic line F1 1.00, two flanking lines 0.00. Report: `results/p3g/report_p3g.md`.

## Nanometre check: detector line vs expert line (2026-12-17, `nm_check_v1.py`, `hybrid_v1.py`, seed 0, 6 min)
- Nothing trained; P3d V1 out-of-fold maps, TRAIN only, matched stretches, 50 random lines per image, gates written first. F1 0.738 is V2 w=0.3; V1 is 0.721.
- G13a passes (expert vs detector median within 7 nm on 5/5: 0.1-6.8), G13c passes, **G13b fails** on both 3.38 nm images: agreement is uninformative there, not a win.
- At 3.38 nm/px random lines read 106-110 nm vs expert 108-112: the median alone is not evidence of membrane. At 5.51 nm/px random-line gaps start at 21-33 nm (10th percentile).
- Hybrid (detector + P3g ridge lines): G14 fails, 0/5; both flanks found at only 12-26% of positions. Report: `results/nm_check/report_nm_check.md`.

## Three means, two states, two sides (2026-12-17, `means_and_modes_v1.py`, seed 0, expert lines, TRAIN)
- Median / arithmetic / harmonic (nm), 17, 26 | 11, 28, 38: 115/121/103*, 111/115/82** | 124/135/119*, 167/171/151, 124/133/116. *G15 fails (rejected places probably thicker). **one 0.8 nm reading; 100 without it.
- Correlation length 0.025-0.150 um (random lines 0.025). Two states: not shown in either group (864, 1384 positions; dip p 0.21, 0.54).
- Two sides differ: G17 fails, 1 of 5 (TEM 11 depth). Prediction came from 1981 rat literature read before the test.
- Report: `results/means_modes/report_means_modes.md`.

## Five measurements (2026-12-17, `measure5_v1.py`, seed 0, TRAIN; ruler unchanged)
- Sub-pixel: 1 reading (0.84 nm, TEM 26; a fit slides onto the other dip). Harmonic TEM 26 81.8 -> 99.6; medians unaffected. Minimum-distance rule proposed, not applied.
- Rejection bias **material** (G18): filling rejected places from neighbours raises medians by 0.7-8.8 nm (TEM 11, 28 above 7). A sensitivity estimate, not a correction; published medians are probably low.
- Orthogonal intercepts (Viana 2022 factors) agree with the ruler within 11 nm (G19 pass). No curvature link (G20 fail). 200-500 nm similarity not confirmed on operator lines (G21 fail; stays post hoc on expert lines).
- Report with the list of affected files: `results/measure5/report_measure5.md`.

## Four prototypes (2026-12-17, app-1.4, `app/prototypes.py`, `app/gap_floor_v1.py` seed 0, 6 min) - RUN; floor is poor
- Measured-width mask, TEM 38: median 127 nm; Dice with the brush band 0.45 (0.58 shared; centred bands max 0.72). Edges ragged: 1 in 10 neighbouring pixels differs > 41 nm.
- Continuity floor (erased gaps, run >= 100 nm flagged in >= 80%): 1000 nm at 5.51 nm px (intact 17%); NOT reached at 3.38 (38% at 1000 nm). "Any refused place" flags intact membrane 58-63% of the time.
- Two maps (unreadable; outside P5-P95) and a one-page fingerprint: work as tools, no new pattern shown. verify_core identical, core.py unchanged. `results/prototypes/report_prototypes.md`.

## Mask display options, brush check (2026-12-17, app-1.5, `smooth_test_v1.py`, `brush_vs_membrane_v1.py`)
- Running median 100 nm on synthetic truth: P90 width error down 1.6-3.3x in all six cases (WORKS as display); filling short refusals painted 12-40% of true-gap places (hides breaks). Both off by default.
- Brush vs light zone between the dark lines: ratio 0.73-1.55 (close on TEM 11, 38); brush constant along a stroke. "Says nothing about thickness" is too strong.

## Width map and a kidney test (2026-12-17, app-1.6, `width_map_test_v1.py`, `kidney_try_v1.py`)
- Thicker/thinner map (median over 300 nm, +/-25%): drawn patches found 100%, false 0% (faint lines 43%); doctor vs automatic line r 0.85-0.92; random lines also get colours (8-25% of places). WORKS as a map of the two-line distance, not proven thickness.
- Mouse kidney (Wellcome B0008764, CC BY 4.0, 6.59 nm/px from the author's text; lines placed by Claude): membrane is one dark band; ruler reads 40%, its "lines" sit at -100/+88 nm; lung detector 0 pieces. FAILS to transfer. `results/other_organs/report_kidney.md`.

## One-dark-band membranes (2026-12-17, app-1.7, `app/other_membranes.py`, `one_band_test_v1.py`, seed 0)
- Inversion + unchanged ruler: FAILS the pass mark (single places off 11-40 nm; on kidney random lines give the same median).
- Width of the dark band (v3; v1, v2 failed): PASSES on test pictures (1-4 nm); kidney 78 nm, 95% read vs 40-49% on random lines. One image, no expert, dark band only. Experimental.

## Held-out test and app-2.0 (2026-12-17, `test_final_v1.py`, `flag_check_v1.py`, seed 0)
- TEM 39/44/46, frozen tools: auto line vs doctor on matched stretches +4.4 / +2.4 / -4.5 nm; F1 0.64 / 0.93 / 0.58; TEM 39 pass mark MET; TEM 46 weak (random further off only 70%).
- Flags: long thick/thin stretches 1.3 per 10 um on membrane vs 0.2 on random lines; break flag finds 38-68% of 500 nm erased gaps, 7-12% of intact too. New one-path interface. `results/app2/report_app2.md`.

## Demo rehearsal: two bugs fixed, scale bars (2026-12-17)
- Detector resampled images whose pixel size was near but not equal to 5.51 nm; a clicked scale bar (5.79 nm, TEM 38 .TIF) left 3 um of membrane instead of 17. Now used as is within 10%: 17.0 um. Dataset files unaffected.
- The new Compare tab marked the doctor's line as seen on every load; now only when ticked. Scale bar on every picture. Guide: `PRESENTATION.md`.

## Speed, micro sign, video script (2026-12-17, `app/parallel.py`)
- Only the open tab is computed; traced lines are measured on 6 cores. TEM 44 first open 33 -> 4 s, mask step 22.7 -> 6.8 s. Checked: ruler results exactly equal to core.measure_lines (TEM 38, 44, both steps, edge cases); all screen numbers and flags identical before and after. core.py unchanged.
- "µm" on the mask overview fixed. `VIDEO_2MIN.md` written.
