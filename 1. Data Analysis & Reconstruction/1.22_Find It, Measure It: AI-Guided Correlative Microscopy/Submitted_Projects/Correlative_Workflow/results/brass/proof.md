# Proof of sample brass

Request: find Cu-rich regions with notable relief and recommend where to measure roughness

Each statement brings the evidence, test, uncertainty and state. All numbers come from `report.json`.

## Expected outputs from the challenge statement

| output | origin in the challenge statement | state | where it is or why it does not apply |
|---|---|---|---|
| detected and segmented features | README, "Expected output"; PDF, "Measurement Workflow", step 1 | value | `results.features.features` |
| depth and RMS of features, with interval | PDF, task 3: estimate feature properties | value | `results.feature_relief.features` |
| features ranked for the request | README, "Expected output"; PDF, task 3 | value | `results.plan.response` |
| composition and relief contrast | PDF, task 1 | value | `results.contrast.bands`; band 0.0279 to 0.111 µm: σ1 of 0.0279 µm below the height (0.0482 µm) and composition (0.4444 µm) |
| geometry from BSD compared to AFM | README, "Expected output"; PDF, task 2 | value | `results.geometry.bands` |
| material classes | PDF, "Measurement Workflow", step 2; "Evaluation" | value | `results.materials.classes` |
| mechanical response | PDF, "Measurement Workflow", step 5 | not applicable | mechanics: the sample configuration has no mechanical channel |
| where to measure next | README, "Expected output"; PDF, task 3 | value | `results.plan.plan` |
| channels that support each conclusion | README, "Expected output"; PDF, task 4 | value | `ledger.contributions` |
| uncertainty of each conclusion | README, "Expected output"; PDF, "Evaluation" | value | `ledger.interval` |

## Contradictions with the metadata

- empty file: bsd_composition_raw: no finite value in composition_raw.tif
- empty file: saved_height_raw: no finite value in height_shape_from_shading_raw.tif

## Registration and contradictions with the metadata

### registration.0: registration of afm_trace on saved_height

- evidence: value 15.9, without interval, on the scale of 0.270 µm
- channels: no published per-channel contribution
- test: correlation peak with z 15.9 (runner-up 8.1); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.440 affine against 0.395 rigid; halves at 0.13 µm
- state: established

### registration.1: registration of eds_cube on bsd_composition

- evidence: value 10.3, without interval, on the scale of 1.48 µm
- channels: no published per-channel contribution
- test: correlation peak with z 10.3 (runner-up 5.5); out-of-fit block agreement 0.56; single estimate: peak width and margin in quadrature
- state: undecidable

## Materials and sample state

### materials.0: composition classes in the EDS

- evidence: value 2, without interval, on the scale of 0.444 µm
- channels: eds_cube (6.17)
- test: Ashman separation D = 3.36 against the threshold 2, with the smaller component at 36.5% of the weight; in case f, in fields of 90 × 90 points, the rule split the one-class Gaussian and the d' = 1 world in 10% of seeds each, always with the smaller component at 3.5% of the weight or less; in splits of the d' worlds from 2 to 4, the smaller component had 18% of the weight or more; the smaller component of the brass is above the 3.5% maximum weight of false splits; Zn fractions of the phases 0.3223 and 0.3819, separated by 3.44 times the Poisson noise per pixel
- state: probable

### state.0: per-pixel class (channel fusion)

- evidence: value 0.114, without interval, on the scale of 0.444 µm
- channels: bsd_composition (0), eds_cube (6.17)
- test: mean posterior of 64 registration draws; pixels per fraction state, without ceiling: undecidable 282719, probable 603413, established 113868; ceiling "probable" of evidence "composition classes in the EDS"
- state: probable

### state.1: own phases of bsd_composition × classes of eds_cube (Dice)

- evidence: value 0.696, interval from 0.633 to 0.694, on the scale of 0.444 µm
- channels: no published per-channel contribution
- test: bsd_composition in the footprint of eds_cube (16 × 16 px), outside dilated pits; Dice 0.696, from 0.633 to 0.694 (5 to 95% of draws); own mixture with D = 1.59 and 95.6% in the brighter component (Zn-rich); chance 2pq ÷ (p + q) = 0.683; above chance in 100% of 64 draws; mirrored 0.612 against 0.620 expected by chance; with D ≤ 2, the components are not two phases by the rule of earlier stages, and the state becomes "undecidable"; the bridge used this channel to choose the direction: chance underestimates the null
- state: undecidable

### state.2: bsd_composition uninformative

- evidence: value uninformative, without interval, on the scale of 0.0279 µm
- channels: bsd_composition (0)
- test: enters with ratio 1; Ashman separation between state classes D = 1.06 ≤ 2, with D ≤ 2 in 100% of 64 draws; a likelihood learned from the labels of eds_cube would be circular
- state: established

### state.3: state height

- evidence: value 0.993, without interval, on the scale of 0.0279 µm
- channels: afm_trace (0.712), saved_height (0.281)
- test: probe afm_trace where it covers; published BSD elsewhere; the zero values of the two are not joined; probe noise per band: 0.0279 to 0.111 µm: not applicable; 0.111 to 0.334 µm: 0.766 nm; 0.334 to 1.115 µm: 0.554 nm
- state: probable

## Contrast

### contrast.0: contrast of se between 0.111 and 0.334 µm: relief

- evidence: value relief, interval from 0.0646 to 0.182, on the scale of 0.334 µm
- channels: afm_trace (0.149)
- test: R² without intercept on odd blocks; ε 0.0002 with the predictors shifted; label in 1.00 of the draws
- state: established

### contrast.1: contrast of bsd_composition between 0.111 and 0.334 µm: relief

- evidence: value relief, interval from 0.0372 to 0.150, on the scale of 0.334 µm
- channels: afm_trace (0.119)
- test: R² without intercept on odd blocks; ε 0.0000 with the predictors shifted; label in 0.98 of the draws
- state: established

### contrast.2: contrast of se between 0.334 and 1.115 µm: relief

- evidence: value relief, interval from -0.00633 to 0.133, on the scale of 1.11 µm
- channels: afm_trace (0.101)
- test: R² without intercept on odd blocks; ε 0.0009 with the predictors shifted; label in 0.94 of the draws
- state: probable

### contrast.3: contrast of bsd_composition between 0.334 and 1.115 µm: relief

- evidence: value relief, interval from 0.0847 to 0.292, on the scale of 1.11 µm
- channels: afm_trace (0.217)
- test: R² without intercept on odd blocks; ε 0.0010 with the predictors shifted; label in 0.97 of the draws
- state: established

### contrast.4: contrast of se between 1.115 and 3.345 µm: undecidable

- evidence: value undecidable, interval from -0.00257 to 0.387, on the scale of 3.35 µm
- channels: afm_trace (0.151), eds_cube (0.101)
- test: R² without intercept on odd blocks; ε 0.0474 with the predictors shifted; label in 0.47 of the draws
- state: undecidable

### contrast.5: contrast of bsd_composition between 1.115 and 3.345 µm: undecidable

- evidence: value undecidable, interval from 0.633 to 0.821, on the scale of 3.35 µm
- channels: afm_trace (0.0793), eds_cube (0.558)
- test: R² without intercept on odd blocks; ε 0.0691 with the predictors shifted; label in 0.52 of the draws
- state: undecidable

## Geometry: BSD and AFM

### geometry.0: the saved height tracks the AFM between 0.0279 and 0.111 µm

- evidence: value 0.295, interval from 0.266 to 0.342, on the scale of 0.111 µm
- channels: bsd_quadrants (0.0574), saved_height (0.0770)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- state: established

### geometry.1: the saved height tracks the AFM between 0.111 and 0.334 µm

- evidence: value 0.599, interval from 0.554 to 0.647, on the scale of 0.334 µm
- channels: bsd_quadrants (0.344), saved_height (0.339)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- state: established

### geometry.2: the saved height tracks the AFM between 0.334 and 1.115 µm

- evidence: value 0.466, interval from 0.247 to 0.657, on the scale of 1.11 µm
- channels: bsd_quadrants (0.182), saved_height (0.211)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- state: established

### geometry.3: published height

- evidence: value saved, without interval, on the scale of 1.11 µm
- channels: no published per-channel contribution
- test: highest average ratio across bands, in blocks outside the fit
- state: probable

## Features and relief

### features.0: pit in se

- evidence: value 1, without interval, on the scale of 0.0279 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### features.1: pit in afm_trace

- evidence: value 1, without interval, on the scale of 0.0482 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### features.2: scratch in afm_trace

- evidence: value 9, without interval, on the scale of 0.0482 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### features.3: region in eds_cube

- evidence: value 2, without interval, on the scale of 0.444 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### relief.0: AFM noise in the band

- evidence: value 1.08, without interval, on the scale of 1.11 µm
- channels: afm_retrace (0.500), afm_trace (0.500)
- test: standard deviation of (trace − aligned retrace) ÷ √2 in the band from 0.111 to 1.11 µm, outside the pit and the border; shift (-0.05; 3.55) px; robust standard deviation of the same difference 0.53 nm; lower limit
- state: established

### relief.1: notable relief

- evidence: value 0.385, without interval, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: block RMS above 3 × noise = 3.24 nm: 99 of 257 blocks outside the pit and 32 of 32 in the pit
- state: established

### relief.2: relative relief

- evidence: value 3, without interval, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: robust z of the log RMS above 3, with the floor of 3 × noise: 3 blocks outside the pit and 22 of 32 in the pit
- state: established

### feature_relief.0: depth of pit 1 in afm_trace

- evidence: value 327, interval from 316 to 342, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 315.5 to 341.9 nm by the ring quartiles; the same mask on the bottom gives median 7.2 nm and maximum 10.1 nm in 11 positions; RMS of 46.95 nm in 20 blocks, 16.21 times the background
- state: hypothesis

### feature_relief.1: depth of scratch 2 in afm_trace

- evidence: value 8.26, interval from -37.5 to 35.0, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from -37.5 to 35.0 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 13.4 nm in 22 positions; RMS of 45.04 nm in 2 blocks, 15.55 times the background
- state: hypothesis

### feature_relief.2: depth of scratch 3 in afm_trace

- evidence: value 21.2, interval from 6.22 to 30.2, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 6.2 to 30.2 nm by the ring quartiles; the same mask on the bottom gives median 7.2 nm and maximum 11.1 nm in 17 positions; RMS of 10.31 nm in 5 blocks, 3.56 times the background
- state: hypothesis

### feature_relief.3: depth of scratch 4 in afm_trace

- evidence: value 15.2, interval from 5.96 to 37.7, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 6.0 to 37.7 nm by the ring quartiles; the same mask on the bottom gives median 5.3 nm and maximum 10.6 nm in 22 positions; RMS of 8.46 nm in 3 blocks, 2.92 times the background
- state: hypothesis

### feature_relief.4: depth of scratch 5 in afm_trace

- evidence: value 13.9, interval from 3.96 to 18.5, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 4.0 to 18.5 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 12.3 nm in 22 positions; RMS of 28.88 nm in 2 blocks, 9.97 times the background
- state: hypothesis

### feature_relief.5: depth of scratch 6 in afm_trace

- evidence: value 13.1, interval from 8.94 to 16.3, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 8.9 to 16.3 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 15.0 nm in 22 positions; RMS of 3.91 nm in 3 blocks, 1.35 times the background
- state: hypothesis

### feature_relief.6: depth of scratch 7 in afm_trace

- evidence: value 23.3, interval from 19.7 to 26.6, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 19.7 to 26.6 nm by the ring quartiles; the same mask on the bottom gives median 6.5 nm and maximum 11.8 nm in 20 positions; RMS of 5.57 nm in 3 blocks, 1.92 times the background
- state: hypothesis

### feature_relief.7: depth of scratch 8 in afm_trace

- evidence: value 30.7, interval from 27.1 to 34.3, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 27.1 to 34.3 nm by the ring quartiles; the same mask on the bottom gives median 5.7 nm and maximum 9.6 nm in 16 positions; RMS of 6.82 nm in 9 blocks, 2.36 times the background
- state: hypothesis

### feature_relief.8: depth of scratch 9 in afm_trace

- evidence: value 29.2, interval from 24.5 to 33.4, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 24.5 to 33.4 nm by the ring quartiles; the same mask on the bottom gives median 6.1 nm and maximum 12.7 nm in 20 positions; RMS of 4.48 nm in 2 blocks, 1.55 times the background
- state: hypothesis

### feature_relief.9: depth of scratch 10 in afm_trace

- evidence: value 26.9, interval from 22.9 to 30.1, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 22.9 to 30.1 nm by the ring quartiles; the same mask on the bottom gives median 6.4 nm and maximum 10.1 nm in 17 positions; RMS of 5.37 nm in 4 blocks, 1.85 times the background
- state: hypothesis

## Response to request, plan and efficiency

### plan.0: request response

- evidence: value 34, interval from 34 to 201, on the scale of 1.35 µm
- channels: no published per-channel contribution
- test: feature: region; material: Cu-rich; relief: RMS in the band from 0.11 to 1.1 µm above the default, 3 × the AFM noise; objective: roughness; high resolution: no; budget: no limit; relief rule: 3 × noise, threshold of 3.24 nm; decided by measurement: 34 satisfy and 179 do not; 167 undecided or only by the base rate
- state: undecidable

### replay.0: the recommended plan reaches the targets before the full raster, and with lower Brier

- evidence: value no winner, interval from 0.0502 to 0.0662, on the scale of 1.35 µm
- channels: no published per-channel contribution
- test: cost of the plan with the tip speed kept (declared hypothesis) and repositioning of 60 s; mean Brier in [0; 5110 s], median [10%; 90%] in 20 seeds: heuristic 0.0572 [0.0502; 0.0662]; random order 0.0575 [0.0483; 0.0665]; full raster 0.0726 [0.0726; 0.0726]; raster with stopping 0.0580 [0.0518; 0.0690]; interlaced raster 0.0419 [0.0345; 0.0542]; against the full raster, the heuristic has lower Brier in 95% of the seeds, reaches F1 ≥ 0.9 earlier in 100% and both in 19 of 20 (f = 0.95); state "undecidable", because the conclusion depends on two conditions: the frame rule: with the rule of the plan on the AFM field, where a frame covers all windows, 19 of 20 seeds; on the state grid, 9 of 20; buying windows until the cost reaches the frame cost, 0 of 20; and the measurement positions: with the EDS<->SEM bridge translation shifted by 1 sigma in y, 71 of 100 seeds, against 94 of 100 without the shift; the win also only appears after afm_frame was added, a change made after seeing the number; counterfactual by cuts: no leakage; declared exemptions: "positions by the registration made with all data (position oracle)" and "each measurement lands exactly where the planner sent it"
- state: undecidable

### replay.1: the BSD order adds information

- evidence: value no winner, interval from -0.00272 to 0.00279, on the scale of 1.35 µm
- channels: no published per-channel contribution
- test: cost of the plan with the tip speed kept (declared hypothesis) and repositioning of 60 s; mean Brier in [0; 5110 s], median [10%; 90%] in 20 seeds: heuristic 0.0572 [0.0502; 0.0662]; random order 0.0575 [0.0483; 0.0665]; full raster 0.0726 [0.0726; 0.0726]; raster with stopping 0.0580 [0.0518; 0.0690]; interlaced raster 0.0419 [0.0345; 0.0542]; mean Brier of the heuristic − that of the random order, paired: -0.0002 [-0.0027; 0.0028]; the heuristic wins in 60% of the seeds; the contract criterion, "beats the random order", was not shown with the real costs; negative control: with the frame, uninformative (F1 without shuffling 0.0012 [-0.0040; 0.0060]: the plan does not use the expensive data when it buys the frame); only with windows, fails with the tip speed kept (F1 without shuffling 0.0318 [-0.0210; 0.1080]) and passes with the frequency kept (0.0869 [0.0383; 0.2327]); the F1 and the "only with windows" of the control were chosen after the number; declared exemptions: "positions by the registration made with all data (position oracle)" and "each measurement lands exactly where the planner sent it"
- state: undecidable

### replay.2: the interlaced raster reaches the targets before the other rasters, and with lower Brier

- evidence: value wins, interval from 0.0345 to 0.0542, on the scale of 1.35 µm
- channels: no published per-channel contribution
- test: cost of the plan with the tip speed kept (declared hypothesis) and repositioning of 60 s; mean Brier in [0; 5110 s], median [10%; 90%] in 20 seeds: heuristic 0.0572 [0.0502; 0.0662]; random order 0.0575 [0.0483; 0.0665]; full raster 0.0726 [0.0726; 0.0726]; raster with stopping 0.0580 [0.0518; 0.0690]; interlaced raster 0.0419 [0.0345; 0.0542]; the interlaced raster reaches F1 ≥ 0.9 earlier and with lower Brier in at least 20 of 20 seeds against each of the two rasters, with each of the 3 repositionings (f = 1.00); median until F1 ≥ 0.9: interlaced raster 680 s; full raster 2690 s; raster with stopping 1170 s; heuristic 1140 s; end: interlaced raster 1266 s; full raster 5110 s; raster with stopping 1206 s; heuristic 1153 s; ceiling "probable": the idea was born after seeing data from this sample; outside this replay: in 60 invented worlds, it beats the raster with stopping in 58 and the full raster in 56; with half the lines, the relief class is the same in 0.995 of the polymer blocks and in 0.992 of the wire ones; it does not choose regions: the gain comes from stopping on the EDS and the first pass with half the lines, and the plan with the same lines arrives before it; not covered: the drift and the repositioning between the two passes; declared exemptions: "positions by the registration made with all data (position oracle)" and "each measurement lands exactly where the planner sent it"
- state: probable
