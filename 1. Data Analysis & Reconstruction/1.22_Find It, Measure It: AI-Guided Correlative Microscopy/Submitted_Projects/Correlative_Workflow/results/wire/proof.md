# Proof of sample wire

Request: find Nb-rich filaments with notable relief and recommend where to map Sn

Each statement brings the evidence, test, uncertainty and state. All numbers come from `report.json`.

## Expected outputs from the challenge statement

| output | origin in the challenge statement | state | where it is or why it does not apply |
|---|---|---|---|
| detected and segmented features | README, "Expected output"; PDF, "Measurement Workflow", step 1 | value | `results.features.features` |
| depth and RMS of features, with interval | PDF, task 3: estimate feature properties | value | `results.feature_relief.features` |
| features ranked for the request | README, "Expected output"; PDF, task 3 | value | `results.plan.response`; cost: the metadata of wire do not include eds_pixel: the plan comes out without cost; order from BSD: wire does not have the height from the BSD; the order is the probability of satisfying |
| composition and relief contrast | PDF, task 1 | value | `results.contrast.bands`; band 0.0279 to 0.111 µm: σ1 of 0.0279 µm below the grid (0.0600 µm), height (0.0400 µm) and composition (0.0600 µm) |
| geometry from BSD compared to AFM | README, "Expected output"; PDF, task 2 | not applicable | geometry from BSD: the wire has no BSD |
| material classes | PDF, "Measurement Workflow", step 2; "Evaluation" | value | `results.materials.classes` |
| mechanical response | PDF, "Measurement Workflow", step 5 | not applicable | mechanics: the sample configuration has no mechanical channel |
| where to measure next | README, "Expected output"; PDF, task 3 | value | `results.plan.plan`; cost: the metadata of wire do not include eds_pixel: the plan comes out without cost; order from BSD: wire does not have the height from the BSD; the order is the probability of satisfying |
| channels that support each conclusion | README, "Expected output"; PDF, task 4 | value | `ledger.contributions` |
| uncertainty of each conclusion | README, "Expected output"; PDF, "Evaluation" | value | `ledger.interval` |

## Contradictions with the metadata

- contradicted metadata: the AFM declared as a 60 µm field fits as a 20 µm field
- contradicted metadata: SE and EDS are not at the common origin given by the metadata

## Registration and contradictions with the metadata

### registration.0: wire AFM scale

- evidence: value 0.333, without interval, on the scale of 0.120 µm
- channels: no published per-channel contribution
- test: se_60: z 5.15 with 60 µm, z 12.04 with 20 µm, r at saved position 0.0002; eds_nb_60: z 5.16 with 60 µm, z 9.09 with 20 µm, r at saved position 0.0068; eds_cu_60: z 5.15 with 60 µm, z 9.08 with 20 µm, r at saved position -0.0073
- state: established

### registration.1: registration of afm_60 on se_60

- evidence: value 12.0, without interval, on the scale of 0.683 µm
- channels: no published per-channel contribution
- test: correlation peak with z 12.0 (runner-up 7.5); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.783 affine against 0.782 rigid; halves at 0.10 µm; single estimate: peak width and margin in quadrature
- state: established

### registration.2: registration of afm_60 on eds_nb_60

- evidence: value 9.09, without interval, on the scale of 0.821 µm
- channels: no published per-channel contribution
- test: correlation peak with z 9.1 (runner-up 7.0); out-of-fit block agreement 1.00; rigid adopted by out-of-fit correlation: 0.746 affine against 0.770 rigid; halves at 0.04 µm; single estimate: peak width and margin in quadrature
- state: established

### registration.3: registration of afm_60 on eds_cu_60

- evidence: value 9.08, without interval, on the scale of 0.825 µm
- channels: no published per-channel contribution
- test: correlation peak with z 9.1 (runner-up 7.0); out-of-fit block agreement 1.00; rigid adopted by out-of-fit correlation: 0.751 affine against 0.775 rigid; halves at 0.03 µm; sign −1 between channels; single estimate: peak width and margin in quadrature
- state: established

### registration.4: registration of se_60 on eds_nb_60

- evidence: value 24.0, without interval, on the scale of 0.505 µm
- channels: no published per-channel contribution
- test: correlation peak with z 24.0 (runner-up 11.4); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.636 affine against 0.540 rigid; halves at 0.38 µm; single estimate: peak width and margin in quadrature
- state: established

### registration.5: wire AFM position by SE (hypothesis 4)

- evidence: value 0.0282, without interval, on the scale of 0.500 µm
- channels: no published per-channel contribution
- test: SE → Nb bridge with z 24.0 and block agreement 1.00; Nb − SE shift at the AFM center (-0.624; -1.520) µm
- state: established

## Materials and sample state

### materials.0: relative classes in the wire

- evidence: value majority element (fraction ≥ 0.5), without interval, on the scale of 0.0600 µm
- channels: no published per-channel contribution
- test: normalized maps, without counts
- state: established

### materials.1: pixels without signal in the wire EDS

- evidence: value 97, without interval, on the scale of 0.0600 µm
- channels: no published per-channel contribution
- test: all four maps are 0: NaN fractions and label −1
- state: established

### materials.2: Cu and Nb nearly complementary

- evidence: value -0.890, without interval, on the scale of 0.0600 µm
- channels: no published per-channel contribution
- test: Pearson r between the Cu and Nb maps in the 999903 pixels with signal
- state: established

### materials.3: Nb₃Sn and Nb not separable

- evidence: value not separable, without interval, on the scale of 0.0600 µm
- channels: no published per-channel contribution
- test: the four maps sum to 1 per pixel; separating Nb₃Sn from Nb would require a calibrated Sn/Nb ratio
- state: established

### state.0: per-pixel class (channel fusion)

- evidence: value 1.00, without interval, on the scale of 0.0600 µm
- channels: eds_nb_60 (0)
- test: mean posterior of 0 registration draws; pixels per fraction state, without ceiling: undecidable 0, probable 0, established 999903; ceiling "established" of evidence "relative classes in the wire"
- state: established

### state.1: state height

- evidence: value 0.111, without interval, on the scale of 0.0600 µm
- channels: afm_60 (0.111)
- test: probe afm_60 where it covers; published BSD elsewhere; the zero values of the two are not joined; probe noise per band: 0.111 to 0.334 µm: not applicable; 0.334 to 1.115 µm: not applicable
- state: established

## Contrast

### contrast.0: contrast of se_60 between 0.111 and 0.334 µm: both

- evidence: value both, interval from 0.350 to 0.439, on the scale of 0.334 µm
- channels: afm_60 (0.139), eds_nb_60 (0.139)
- test: R² without intercept on odd blocks; ε 0.0002 with the predictors shifted; label in 1.00 of the draws
- state: established

### contrast.1: contrast of se_60 between 0.334 and 1.115 µm: both

- evidence: value both, interval from 0.818 to 0.870, on the scale of 1.11 µm
- channels: afm_60 (0.132), eds_nb_60 (0.130)
- test: R² without intercept on odd blocks; ε 0.0199 with the predictors shifted; label in 1.00 of the draws; shared part not separable
- state: established

### contrast.2: contrast of se_60 between 1.115 and 3.345 µm: composition

- evidence: value composition, interval from 0.805 to 0.887, on the scale of 3.35 µm
- channels: afm_60 (0.0189), eds_nb_60 (0.191)
- test: R² without intercept on odd blocks; ε 0.0689 with the predictors shifted; label in 1.00 of the draws; shared part not separable
- state: established

## Geometry: BSD and AFM

### geometry.0: relief Nb-rich − Cu on the wire

- evidence: value 143, interval from 133 to 155, on the scale of 5.00 µm
- channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 105.8 to 146.5 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- state: established

### geometry.1: relief Sn-rich − Cu on the wire

- evidence: value 137, interval from 126 to 149, on the scale of 5.00 µm
- channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 99.3 to 139.0 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- state: established

### geometry.2: relief Ta − Cu on the wire

- evidence: value 138, interval from 127 to 147, on the scale of 5.00 µm
- channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 102.6 to 140.0 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- state: established

### geometry.3: relief mixed − Cu on the wire

- evidence: value 111, interval from 101 to 119, on the scale of 5.00 µm
- channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 75.2 to 108.4 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- state: established

### geometry.4: EDS filaments × high AFM relief (Dice)

- evidence: value 0.800, interval from 0.783 to 0.814, on the scale of 0.0600 µm
- channels: no published per-channel contribution
- test: pixels of EDS class Nb-rich against the high component of the two-Gaussian mixture on high-pass height in the coverage, rule fixed before the Dice and valid with D > 2.0 (D of 2.34); chance of 0.536; interval from 64 block draws on the mean transform; with registration drawn jointly, from 0.725 to 0.797, and above chance in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- state: established

## Features and relief

### features.0: scratch in afm_60

- evidence: value 17, without interval, on the scale of 0.0400 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### features.1: filament in eds_nb_60

- evidence: value 73, without interval, on the scale of 0.0600 µm
- channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- state: hypothesis

### relief.0: relative relief

- evidence: value 2, without interval, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: robust z of the log RMS above 3, without the floor of 3 × noise: 2 blocks outside the pit and 0 of 0 in the pit
- state: probable

### feature_relief.0: depth of scratch 0 in afm_60

- evidence: value 201, interval from 153 to 226, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 153.0 to 226.4 nm by the ring quartiles; no null position away from the features; RMS of 63.10 nm in 3 blocks, 1.12 times the background
- state: hypothesis

### feature_relief.1: depth of scratch 1 in afm_60

- evidence: value 86.9, interval from 45.5 to 182, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 45.5 to 181.9 nm by the ring quartiles; no null position away from the features; RMS of 60.99 nm in 3 blocks, 1.08 times the background
- state: hypothesis

### feature_relief.2: depth of scratch 2 in afm_60

- evidence: value 203, interval from 168 to 227, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 167.5 to 227.3 nm by the ring quartiles; no null position away from the features; RMS of 42.07 nm in 3 blocks, 0.74 times the background
- state: hypothesis

### feature_relief.3: depth of scratch 3 in afm_60

- evidence: value 154, interval from 113 to 180, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 112.6 to 179.8 nm by the ring quartiles; no null position away from the features; RMS of 51.82 nm in 2 blocks, 0.92 times the background
- state: hypothesis

### feature_relief.4: depth of scratch 4 in afm_60

- evidence: value 196, interval from 114 to 220, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 113.9 to 220.3 nm by the ring quartiles; no null position away from the features; RMS of 54.13 nm in 3 blocks, 0.96 times the background
- state: hypothesis

### feature_relief.5: depth of scratch 5 in afm_60

- evidence: value 175, interval from 92.6 to 301, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 92.6 to 300.6 nm by the ring quartiles; no null position away from the features; RMS of 70.16 nm in 6 blocks, 1.24 times the background
- state: hypothesis

### feature_relief.6: depth of scratch 6 in afm_60

- evidence: value 98.3, interval from 31.6 to 193, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 31.6 to 193.1 nm by the ring quartiles; no null position away from the features; RMS of 72.30 nm in 3 blocks, 1.28 times the background
- state: hypothesis

### feature_relief.7: depth of scratch 7 in afm_60

- evidence: value 73.1, interval from 42.8 to 145, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 42.8 to 145.3 nm by the ring quartiles; no null position away from the features; RMS of 53.72 nm in 4 blocks, 0.95 times the background
- state: hypothesis

### feature_relief.8: depth of scratch 8 in afm_60

- evidence: value 205, interval from 104 to 236, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 103.7 to 236.2 nm by the ring quartiles; no null position away from the features; RMS of 60.72 nm in 7 blocks, 1.07 times the background
- state: hypothesis

### feature_relief.9: depth of scratch 9 in afm_60

- evidence: value 239, interval from 203 to 267, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 202.7 to 266.8 nm by the ring quartiles; no null position away from the features; RMS of 49.08 nm in 7 blocks, 0.87 times the background
- state: hypothesis

### feature_relief.10: depth of scratch 10 in afm_60

- evidence: value 98.6, interval from 26.9 to 237, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 26.9 to 237.1 nm by the ring quartiles; the same mask on the bottom gives median 7.2 nm and maximum 7.2 nm in 1 positions; RMS of 57.85 nm in 3 blocks, 1.02 times the background
- state: hypothesis

### feature_relief.11: depth of scratch 11 in afm_60

- evidence: value 168, interval from 57.4 to 248, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 57.4 to 247.6 nm by the ring quartiles; no null position away from the features; RMS of 90.62 nm in 1 block, 1.60 times the background
- state: hypothesis

### feature_relief.12: depth of scratch 12 in afm_60

- evidence: value 183, interval from 108 to 225, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 107.8 to 224.8 nm by the ring quartiles; no null position away from the features; RMS of 56.64 nm in 3 blocks, 1.00 times the background
- state: hypothesis

### feature_relief.13: depth of scratch 13 in afm_60

- evidence: value 261, interval from 170 to 298, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 170.0 to 297.8 nm by the ring quartiles; no null position away from the features; RMS of 67.45 nm in 5 blocks, 1.19 times the background
- state: hypothesis

### feature_relief.14: depth of scratch 14 in afm_60

- evidence: value 151, interval from 40.3 to 227, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 40.3 to 227.2 nm by the ring quartiles; no null position away from the features; RMS of 66.87 nm in 3 blocks, 1.18 times the background
- state: hypothesis

### feature_relief.15: depth of scratch 15 in afm_60

- evidence: value 126, interval from 75.8 to 213, on the scale of 1.35 µm
- channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 75.8 to 213.4 nm by the ring quartiles; no null position away from the features; RMS of 78.10 nm in 1 block, 1.38 times the background
- state: hypothesis

## Response to request, plan and efficiency

### plan.0: request response

- evidence: value 0, interval from 0 to 1464, on the scale of 1.35 µm
- channels: no published per-channel contribution
- test: feature: filament; material: Nb-rich; relief: RMS in the band from 0.11 to 1.1 µm above the rest of the field, by the relative rule: robust z of the log RMS greater than 3; objective: composition of Sn; high resolution: no; budget: no limit; relief rule: relative; decided by measurement: 0 satisfy and 385 do not; 1464 undecided or only by the base rate
- state: undecidable
