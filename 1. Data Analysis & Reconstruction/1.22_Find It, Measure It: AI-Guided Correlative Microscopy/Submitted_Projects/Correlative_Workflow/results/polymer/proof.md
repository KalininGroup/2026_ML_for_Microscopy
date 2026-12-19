# Proof of sample polymer

Request: find soft domains and recommend where to measure stiffness at high resolution

Each statement brings the evidence, test, uncertainty and state. All numbers come from `report.json`.

## Expected outputs from the challenge statement

| output | origin in the challenge statement | state | where it is or why it does not apply |
|---|---|---|---|
| detected and segmented features | README, "Expected output"; PDF, "Measurement Workflow", step 1 | value | `results.features.features` |
| depth and RMS of features, with interval | PDF, task 3: estimate feature properties | value | `results.feature_relief.features` |
| features ranked for the request | README, "Expected output"; PDF, task 3 | value | `results.plan.response`; order from BSD: the request has no applicable relief predicate; the order is the probability of satisfying |
| composition and relief contrast | PDF, task 1 | value | `results.contrast.bands`; band 0.0279 to 0.111 µm: σ1 of 0.0279 µm below the grid (0.0400 µm) and height (0.0440 µm); composition: the material comes from fire_stiffness, which does not measure composition |
| geometry from BSD compared to AFM | README, "Expected output"; PDF, task 2 | value | `results.geometry.bands`; band 0.0279 to 0.111 µm: σ1 of 0.70 px, below 1 px |
| material classes | PDF, "Measurement Workflow", step 2; "Evaluation" | value | `results.materials.classes` |
| mechanical response | PDF, "Measurement Workflow", step 5 | value | `results.state.mechanics`; band 0.0279 to 0.111 µm: σ1 of 0.63 px of the grid, below 1 px |
| where to measure next | README, "Expected output"; PDF, task 3 | value | `results.plan.plan`; order from BSD: the request has no applicable relief predicate; the order is the probability of satisfying |
| channels that support each conclusion | README, "Expected output"; PDF, task 4 | value | `ledger.contributions` |
| uncertainty of each conclusion | README, "Expected output"; PDF, "Evaluation" | value | `ledger.interval` |

## Contradictions with the metadata

- contradicted metadata: afm_trace fits the nominal position from the sidecars at 4.453 µm, with scale 1.030
- contradicted metadata: se_15kv fits the nominal position from the sidecars at 8.887 µm, with scale 1.007

## Registration and contradictions with the metadata

### registration.0: registration of afm_trace on saved_height

- evidence: value 23.2, without interval, on the scale of 0.309 µm
- channels: no published per-channel contribution
- test: correlation peak with z 23.2 (runner-up 8.9); out-of-fit block agreement 0.94; rigid adopted by out-of-fit correlation: 0.423 affine against 0.611 rigid; halves at 0.17 µm
- state: probable

### registration.1: registration of se_15kv on se_7kv

- evidence: value 32.0, without interval, on the scale of 0.275 µm
- channels: no published per-channel contribution
- test: correlation peak with z 32.0 (runner-up 12.2); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.406 affine against 0.355 rigid; halves at 0.05 µm; single estimate: peak width and margin in quadrature
- state: established

## Materials and sample state

### materials.0: stiffness classes in FIRE

- evidence: value 2, without interval, on the scale of 0.0440 µm
- channels: fire_stiffness (6.81)
- test: Ashman separation D = 2.79 against the threshold 2, with the smaller component at 11.6% of the weight; for case f, the rule never split a single class into fields of 256 × 256 points (0% of seeds in the three single-class worlds) and, in the asymmetric world with d' = 3, produced two classes for only 50% of seeds: the error is toward fewer classes; in fields of 90 × 90 points, the rule split the one-class Gaussian and the d' = 1 world in 10% of seeds each, always with the smaller component at 3.5% of the weight or less; in splits of the d' worlds from 2 to 4, the smaller component had 18% of the weight or more
- state: probable

### materials.1: Blind EDS on polymer

- evidence: value 0.00240, without interval, on the scale of 0.444 µm
- channels: eds_cube (0)
- test: Si K dispersion between pixels, without the slow variation: 92.9 counts, against 90.7 expected from Poisson noise
- state: established

### state.0: per-pixel class (channel fusion)

- evidence: value 0.968, without interval, on the scale of 0.0440 µm
- channels: eds_cube (0), fire_stiffness (6.81)
- test: mean posterior of 0 registration draws; pixels per fraction state, without ceiling: undecidable 1057, probable 6928, established 242015; ceiling "probable" of evidence "stiffness classes in FIRE"
- state: probable

### state.1: eds_cube uninformative

- evidence: value uninformative, without interval, on the scale of 0.444 µm
- channels: eds_cube (0)
- test: enters with ratio 1; evidence "Blind EDS on polymer" of materials: Si K dispersion between pixels, without the slow variation: 92.9 counts, against 90.7 expected from Poisson noise
- state: established

### state.2: state height

- evidence: value 1.00, without interval, on the scale of 0.0440 µm
- channels: fire_topography (1.00)
- test: probe fire_topography where it covers; published BSD elsewhere; the zero values of the two are not joined; probe noise per band: 0.111 to 0.334 µm: 0.587 nm; 0.334 to 1.115 µm: 0.489 nm
- state: established

## Contrast

### contrast.0: contrast of se_7kv between 0.111 and 0.334 µm: relief

- evidence: value relief, interval from 0.00479 to 0.241, on the scale of 0.334 µm
- channels: afm_trace (0.180)
- test: R² without intercept on odd blocks; ε 0.0011 with the predictors shifted; label in 0.95 of the draws
- state: established

### contrast.1: contrast of se_15kv between 0.111 and 0.334 µm: relief

- evidence: value relief, interval from 0.0320 to 0.136, on the scale of 0.334 µm
- channels: afm_trace (0.102)
- test: R² without intercept on odd blocks; ε 0.0035 with the predictors shifted; label in 1.00 of the draws
- state: established

### contrast.2: contrast of bsd_composition between 0.111 and 0.334 µm: relief

- evidence: value relief, interval from 0.113 to 0.276, on the scale of 0.334 µm
- channels: afm_trace (0.230)
- test: R² without intercept on odd blocks; ε 0.0020 with the predictors shifted; label in 1.00 of the draws
- state: established

### contrast.3: contrast of se_7kv between 0.334 and 1.115 µm: relief

- evidence: value relief, interval from -0.0275 to 0.132, on the scale of 1.11 µm
- channels: afm_trace (0.0651)
- test: R² without intercept on odd blocks; ε 0.0023 with the predictors shifted; label in 0.78 of the draws
- state: probable

### contrast.4: contrast of se_15kv between 0.334 and 1.115 µm: relief

- evidence: value relief, interval from 0.151 to 0.370, on the scale of 1.11 µm
- channels: afm_trace (0.267)
- test: R² without intercept on odd blocks; ε 0.0026 with the predictors shifted; label in 1.00 of the draws
- state: established

### contrast.5: contrast of bsd_composition between 0.334 and 1.115 µm: relief

- evidence: value relief, interval from 0.419 to 0.598, on the scale of 1.11 µm
- channels: afm_trace (0.514)
- test: R² without intercept on odd blocks; ε 0.0069 with the predictors shifted; label in 1.00 of the draws
- state: established

### contrast.6: contrast of se_7kv between 1.115 and 3.345 µm: undecidable

- evidence: value undecidable, interval from -0.316 to 0.0111, on the scale of 3.35 µm
- channels: afm_trace (-0.0199)
- test: R² without intercept on odd blocks; ε 0.0362 with the predictors shifted; label in 0.97 of the draws
- state: undecidable

### contrast.7: contrast of se_15kv between 1.115 and 3.345 µm: relief

- evidence: value relief, interval from -0.0695 to 0.182, on the scale of 3.35 µm
- channels: afm_trace (0.114)
- test: R² without intercept on odd blocks; ε 0.0329 with the predictors shifted; label in 0.80 of the draws
- state: probable

### contrast.8: contrast of bsd_composition between 1.115 and 3.345 µm: relief

- evidence: value relief, interval from 0.202 to 0.660, on the scale of 3.35 µm
- channels: afm_trace (0.494)
- test: R² without intercept on odd blocks; ε 0.0549 with the predictors shifted; label in 0.98 of the draws
- state: established

## Geometry: BSD and AFM

### geometry.0: the saved height tracks the AFM between 0.111 and 0.334 µm

- evidence: value 0.859, interval from 0.676 to 0.985, on the scale of 0.334 µm
- channels: bsd_quadrants (0.372), saved_height (0.391)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- state: established

### geometry.1: the saved height tracks the AFM between 0.334 and 1.115 µm

- evidence: value 0.945, interval from 0.782 to 1.03, on the scale of 1.11 µm
- channels: bsd_quadrants (0.578), saved_height (0.579)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- state: established

### geometry.2: published height

- evidence: value saved, without interval, on the scale of 1.11 µm
- channels: no published per-channel contribution
- test: highest average ratio across bands, in blocks outside the fit
- state: established

## Features and relief

### features.0: scratch in afm_trace

- evidence: value 8, without interval, on the scale of 0.0440 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### features.1: disk in fire_stiffness

- evidence: value 43, without interval, on the scale of 0.0440 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### features.2: domain in fire_stiffness

- evidence: value 16, without interval, on the scale of 0.0440 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### relief.0: AFM noise in the band

- evidence: value 6.07, without interval, on the scale of 1.11 µm
- channels: afm_retrace (0.500), afm_trace (0.500)
- test: standard deviation of (trace − aligned retrace) ÷ √2 in the band from 0.111 to 1.11 µm, outside the pit and the border; shift (0.05; 8.15) px; robust standard deviation of the same difference 2.34 nm; lower limit
- state: established

### relief.1: notable relief

- evidence: value 0.0703, without interval, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: block RMS above 3 × noise = 18.21 nm: 18 of 256 blocks outside the pit and 0 of 0 in the pit
- state: established

### relief.2: relative relief

- evidence: value 0, without interval, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: robust z of the log RMS above 3, with the floor of 3 × noise: 0 blocks outside the pit and 0 of 0 in the pit
- state: established

### feature_relief.0: depth of scratch 0 in afm_trace

- evidence: value 2.60, interval from 0.579 to 6.13, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 0.6 to 6.1 nm by the ring quartiles; the same mask on the bottom gives median 5.8 nm and maximum 40.6 nm in 33 positions; RMS of 10.91 nm in 2 blocks, 2.30 times the background
- state: hypothesis

### feature_relief.1: depth of scratch 1 in afm_trace

- evidence: value 8.27, interval from 5.07 to 11.8, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 5.1 to 11.8 nm by the ring quartiles; the same mask on the bottom gives median 6.9 nm and maximum 22.5 nm in 32 positions; RMS of 7.28 nm in 4 blocks, 1.53 times the background
- state: hypothesis

### feature_relief.2: depth of scratch 2 in afm_trace

- evidence: value 19.3, interval from 15.8 to 22.7, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 15.8 to 22.7 nm by the ring quartiles; the same mask on the bottom gives median 3.8 nm and maximum 16.2 nm in 32 positions; RMS of 10.13 nm in 1 block, 2.14 times the background
- state: hypothesis

### feature_relief.3: depth of scratch 3 in afm_trace

- evidence: value 12.4, interval from 8.53 to 16.6, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 8.5 to 16.6 nm by the ring quartiles; the same mask on the bottom gives median 4.5 nm and maximum 14.7 nm in 33 positions; RMS of 9.85 nm in 1 block, 2.08 times the background
- state: hypothesis

### feature_relief.4: depth of scratch 4 in afm_trace

- evidence: value 24.5, interval from 18.2 to 31.0, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 18.2 to 31.0 nm by the ring quartiles; the same mask on the bottom gives median 5.5 nm and maximum 23.9 nm in 33 positions; RMS of 7.97 nm in 3 blocks, 1.68 times the background
- state: hypothesis

### feature_relief.5: depth of scratch 5 in afm_trace

- evidence: value 21.2, interval from 16.4 to 25.7, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 16.4 to 25.7 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 15.8 nm in 33 positions; RMS of 8.66 nm in 2 blocks, 1.83 times the background
- state: hypothesis

### feature_relief.6: depth of scratch 6 in afm_trace

- evidence: value 72.5, interval from 66.6 to 80.1, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 66.6 to 80.1 nm by the ring quartiles; the same mask on the bottom gives median 5.3 nm and maximum 14.0 nm in 27 positions; RMS of 11.17 nm in 5 blocks, 2.36 times the background
- state: hypothesis

### feature_relief.7: depth of scratch 7 in afm_trace

- evidence: value 26.8, interval from 21.0 to 32.4, on the scale of 1.35 µm
- channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 21.0 to 32.4 nm by the ring quartiles; the same mask on the bottom gives median 3.9 nm and maximum 17.1 nm in 32 positions; RMS of 5.89 nm in 1 block, 1.24 times the background
- state: hypothesis

## Response to request, plan and efficiency

### plan.0: request response

- evidence: value 0, interval from 0 to 116, on the scale of 1.35 µm
- channels: no published per-channel contribution
- test: feature: domain; material: soft; relief: no predicate; objective: stiffness; high resolution: yes; budget: no limit; relief rule: none; objective measurement with step of 0.01 µm, the tip diameter; decided by measurement: 0 satisfy and 140 do not; 116 undecided or only by the base rate
- state: undecidable
