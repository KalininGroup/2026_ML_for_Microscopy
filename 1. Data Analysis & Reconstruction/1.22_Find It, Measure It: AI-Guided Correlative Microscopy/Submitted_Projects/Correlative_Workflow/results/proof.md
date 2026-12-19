# Evidence behind the conclusions

## Requests

- brass: find Cu-rich regions with notable relief and recommend where to measure roughness
- polymer: find soft domains and recommend where to measure stiffness at high resolution
- wire: find Nb-rich filaments with notable relief and recommend where to map Sn

## Expected outputs from the challenge statement

| output | brass | polymer | wire |
|---|---|---|---|
| detected and segmented features | value | value | value |
| depth and RMS of features, with interval | value | value | value |
| features ranked for the request | value | value | value |
| composition and relief contrast | value | value | value |
| geometry from BSD compared to AFM | value | value | not applicable: geometry from BSD: the wire has no BSD |
| material classes | value | value | value |
| mechanical response | not applicable: mechanics: the sample configuration has no mechanical channel | value | not applicable: mechanics: the sample configuration has no mechanical channel |
| where to measure next | value | value | value |
| channels that support each conclusion | value | value | value |
| uncertainty of each conclusion | value | value | value |

## Contradictions with the metadata

- brass, empty file: bsd_composition_raw: no finite value in composition_raw.tif
- brass, empty file: saved_height_raw: no finite value in height_shape_from_shading_raw.tif
- polymer, contradicted metadata: afm_trace fits the nominal position from the sidecars at 4.453 µm, with scale 1.030
- polymer, contradicted metadata: se_15kv fits the nominal position from the sidecars at 8.887 µm, with scale 1.007
- wire, contradicted metadata: the AFM declared as a 60 µm field fits as a 20 µm field
- wire, contradicted metadata: SE and EDS are not at the common origin given by the metadata

## Where each line comes from

Each block below is an entry from a sample's ledger, without summary or merging. The evidence is the value, the scale, and the per-channel contributions of the entry; the test is as the stage wrote it; the uncertainty is the interval that the stage published; the state is what the stage published in the ledger. This proof does not assign state nor describe the rule of each stage. What a sample does not allow is output as "not applicable", with the reason the stage recorded. Everything comes from `comparison.json`, assembled only from the three `report.json`.

## Registration and contradictions with the metadata

Evaluation criteria: quality of multimodal reasoning.

### registration of afm_trace on saved_height (brass:registration.0)

- evidence: value 15.9, on the scale of 0.270 µm; channels: no published per-channel contribution
- test: correlation peak with z 15.9 (runner-up 8.1); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.440 affine against 0.395 rigid; halves at 0.13 µm
- uncertainty: no published interval
- state: established

### registration of eds_cube on bsd_composition (brass:registration.1)

- evidence: value 10.3, on the scale of 1.48 µm; channels: no published per-channel contribution
- test: correlation peak with z 10.3 (runner-up 5.5); out-of-fit block agreement 0.56; single estimate: peak width and margin in quadrature
- uncertainty: no published interval
- state: undecidable

### registration of afm_trace on saved_height (polymer:registration.0)

- evidence: value 23.2, on the scale of 0.309 µm; channels: no published per-channel contribution
- test: correlation peak with z 23.2 (runner-up 8.9); out-of-fit block agreement 0.94; rigid adopted by out-of-fit correlation: 0.423 affine against 0.611 rigid; halves at 0.17 µm
- uncertainty: no published interval
- state: probable

### registration of se_15kv on se_7kv (polymer:registration.1)

- evidence: value 32.0, on the scale of 0.275 µm; channels: no published per-channel contribution
- test: correlation peak with z 32.0 (runner-up 12.2); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.406 affine against 0.355 rigid; halves at 0.05 µm; single estimate: peak width and margin in quadrature
- uncertainty: no published interval
- state: established

### wire AFM scale (wire:registration.0)

- evidence: value 0.333, on the scale of 0.120 µm; channels: no published per-channel contribution
- test: se_60: z 5.15 with 60 µm, z 12.04 with 20 µm, r at saved position 0.0002; eds_nb_60: z 5.16 with 60 µm, z 9.09 with 20 µm, r at saved position 0.0068; eds_cu_60: z 5.15 with 60 µm, z 9.08 with 20 µm, r at saved position -0.0073
- uncertainty: no published interval
- state: established

### registration of afm_60 on se_60 (wire:registration.1)

- evidence: value 12.0, on the scale of 0.683 µm; channels: no published per-channel contribution
- test: correlation peak with z 12.0 (runner-up 7.5); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.783 affine against 0.782 rigid; halves at 0.10 µm; single estimate: peak width and margin in quadrature
- uncertainty: no published interval
- state: established

### registration of afm_60 on eds_nb_60 (wire:registration.2)

- evidence: value 9.09, on the scale of 0.821 µm; channels: no published per-channel contribution
- test: correlation peak with z 9.1 (runner-up 7.0); out-of-fit block agreement 1.00; rigid adopted by out-of-fit correlation: 0.746 affine against 0.770 rigid; halves at 0.04 µm; single estimate: peak width and margin in quadrature
- uncertainty: no published interval
- state: established

### registration of afm_60 on eds_cu_60 (wire:registration.3)

- evidence: value 9.08, on the scale of 0.825 µm; channels: no published per-channel contribution
- test: correlation peak with z 9.1 (runner-up 7.0); out-of-fit block agreement 1.00; rigid adopted by out-of-fit correlation: 0.751 affine against 0.775 rigid; halves at 0.03 µm; sign −1 between channels; single estimate: peak width and margin in quadrature
- uncertainty: no published interval
- state: established

### registration of se_60 on eds_nb_60 (wire:registration.4)

- evidence: value 24.0, on the scale of 0.505 µm; channels: no published per-channel contribution
- test: correlation peak with z 24.0 (runner-up 11.4); out-of-fit block agreement 1.00; affine adopted by out-of-fit correlation: 0.636 affine against 0.540 rigid; halves at 0.38 µm; single estimate: peak width and margin in quadrature
- uncertainty: no published interval
- state: established

### wire AFM position by SE (hypothesis 4) (wire:registration.5)

- evidence: value 0.0282, on the scale of 0.500 µm; channels: no published per-channel contribution
- test: SE → Nb bridge with z 24.0 and block agreement 1.00; Nb − SE shift at the AFM center (-0.624; -1.520) µm
- uncertainty: no published interval
- state: established

## Materials and sample state

Evaluation criteria: EDS-supported material classification.

### composition classes in the EDS (brass:materials.0)

- evidence: value 2, on the scale of 0.444 µm; channels: eds_cube (6.17)
- test: Ashman separation D = 3.36 against the threshold 2, with the smaller component at 36.5% of the weight; in case f, in fields of 90 × 90 points, the rule split the one-class Gaussian and the d' = 1 world in 10% of seeds each, always with the smaller component at 3.5% of the weight or less; in splits of the d' worlds from 2 to 4, the smaller component had 18% of the weight or more; the smaller component of the brass is above the 3.5% maximum weight of false splits; Zn fractions of the phases 0.3223 and 0.3819, separated by 3.44 times the Poisson noise per pixel
- uncertainty: no published interval
- state: probable

### per-pixel class (channel fusion) (brass:state.0)

- evidence: value 0.114, on the scale of 0.444 µm; channels: bsd_composition (0), eds_cube (6.17)
- test: mean posterior of 64 registration draws; pixels per fraction state, without ceiling: undecidable 282719, probable 603413, established 113868; ceiling "probable" of evidence "composition classes in the EDS"
- uncertainty: no published interval
- state: probable

### own phases of bsd_composition × classes of eds_cube (Dice) (brass:state.1)

- evidence: value 0.696, on the scale of 0.444 µm; channels: no published per-channel contribution
- test: bsd_composition in the footprint of eds_cube (16 × 16 px), outside dilated pits; Dice 0.696, from 0.633 to 0.694 (5 to 95% of draws); own mixture with D = 1.59 and 95.6% in the brighter component (Zn-rich); chance 2pq ÷ (p + q) = 0.683; above chance in 100% of 64 draws; mirrored 0.612 against 0.620 expected by chance; with D ≤ 2, the components are not two phases by the rule of earlier stages, and the state becomes "undecidable"; the bridge used this channel to choose the direction: chance underestimates the null
- uncertainty: from 0.633 to 0.694
- state: undecidable

### bsd_composition uninformative (brass:state.2)

- evidence: value uninformative, on the scale of 0.0279 µm; channels: bsd_composition (0)
- test: enters with ratio 1; Ashman separation between state classes D = 1.06 ≤ 2, with D ≤ 2 in 100% of 64 draws; a likelihood learned from the labels of eds_cube would be circular
- uncertainty: no published interval
- state: established

### state height (brass:state.3)

- evidence: value 0.993, on the scale of 0.0279 µm; channels: afm_trace (0.712), saved_height (0.281)
- test: probe afm_trace where it covers; published BSD elsewhere; the zero values of the two are not joined; probe noise per band: 0.0279 to 0.111 µm: not applicable; 0.111 to 0.334 µm: 0.766 nm; 0.334 to 1.115 µm: 0.554 nm
- uncertainty: no published interval
- state: probable

### Not applicable: mechanics (brass:state)

- reason: the sample configuration has no mechanical channel

### Not applicable: probe height in 0.0279 to 0.111 µm (brass:state)

- reason: afm_trace: σ1 of 0.58 px of the probe, below 1 px

### stiffness classes in FIRE (polymer:materials.0)

- evidence: value 2, on the scale of 0.0440 µm; channels: fire_stiffness (6.81)
- test: Ashman separation D = 2.79 against the threshold 2, with the smaller component at 11.6% of the weight; for case f, the rule never split a single class into fields of 256 × 256 points (0% of seeds in the three single-class worlds) and, in the asymmetric world with d' = 3, produced two classes for only 50% of seeds: the error is toward fewer classes; in fields of 90 × 90 points, the rule split the one-class Gaussian and the d' = 1 world in 10% of seeds each, always with the smaller component at 3.5% of the weight or less; in splits of the d' worlds from 2 to 4, the smaller component had 18% of the weight or more
- uncertainty: no published interval
- state: probable

### Blind EDS on polymer (polymer:materials.1)

- evidence: value 0.00240, on the scale of 0.444 µm; channels: eds_cube (0)
- test: Si K dispersion between pixels, without the slow variation: 92.9 counts, against 90.7 expected from Poisson noise
- uncertainty: no published interval
- state: established

### per-pixel class (channel fusion) (polymer:state.0)

- evidence: value 0.968, on the scale of 0.0440 µm; channels: eds_cube (0), fire_stiffness (6.81)
- test: mean posterior of 0 registration draws; pixels per fraction state, without ceiling: undecidable 1057, probable 6928, established 242015; ceiling "probable" of evidence "stiffness classes in FIRE"
- uncertainty: no published interval
- state: probable

### eds_cube uninformative (polymer:state.1)

- evidence: value uninformative, on the scale of 0.444 µm; channels: eds_cube (0)
- test: enters with ratio 1; evidence "Blind EDS on polymer" of materials: Si K dispersion between pixels, without the slow variation: 92.9 counts, against 90.7 expected from Poisson noise
- uncertainty: no published interval
- state: established

### state height (polymer:state.2)

- evidence: value 1.00, on the scale of 0.0440 µm; channels: fire_topography (1.00)
- test: probe fire_topography where it covers; published BSD elsewhere; the zero values of the two are not joined; probe noise per band: 0.111 to 0.334 µm: 0.587 nm; 0.334 to 1.115 µm: 0.489 nm
- uncertainty: no published interval
- state: established

### Not applicable: band 0.0279 to 0.111 µm (polymer:state)

- reason: σ1 of 0.63 px of the grid, below 1 px

### relative classes in the wire (wire:materials.0)

- evidence: value majority element (fraction ≥ 0.5), on the scale of 0.0600 µm; channels: no published per-channel contribution
- test: normalized maps, without counts
- uncertainty: no published interval
- state: established

### pixels without signal in the wire EDS (wire:materials.1)

- evidence: value 97, on the scale of 0.0600 µm; channels: no published per-channel contribution
- test: all four maps are 0: NaN fractions and label −1
- uncertainty: no published interval
- state: established

### Cu and Nb nearly complementary (wire:materials.2)

- evidence: value -0.890, on the scale of 0.0600 µm; channels: no published per-channel contribution
- test: Pearson r between the Cu and Nb maps in the 999903 pixels with signal
- uncertainty: no published interval
- state: established

### Nb₃Sn and Nb not separable (wire:materials.3)

- evidence: value not separable, on the scale of 0.0600 µm; channels: no published per-channel contribution
- test: the four maps sum to 1 per pixel; separating Nb₃Sn from Nb would require a calibrated Sn/Nb ratio
- uncertainty: no published interval
- state: established

### per-pixel class (channel fusion) (wire:state.0)

- evidence: value 1.00, on the scale of 0.0600 µm; channels: eds_nb_60 (0)
- test: mean posterior of 0 registration draws; pixels per fraction state, without ceiling: undecidable 0, probable 0, established 999903; ceiling "established" of evidence "relative classes in the wire"
- uncertainty: no published interval
- state: established

### state height (wire:state.1)

- evidence: value 0.111, on the scale of 0.0600 µm; channels: afm_60 (0.111)
- test: probe afm_60 where it covers; published BSD elsewhere; the zero values of the two are not joined; probe noise per band: 0.111 to 0.334 µm: not applicable; 0.334 to 1.115 µm: not applicable
- uncertainty: no published interval
- state: established

### Not applicable: band 0.0279 to 0.111 µm (wire:state)

- reason: σ1 of 0.47 px of the grid, below 1 px

### Not applicable: mechanics (wire:state)

- reason: the sample configuration has no mechanical channel

### Not applicable: probe noise in 0.111 to 0.334 µm (wire:state)

- reason: afm_60: no retrace; the variance is only from registration, a lower bound

### Not applicable: probe noise in 0.334 to 1.115 µm (wire:state)

- reason: afm_60: no retrace; the variance is only from registration, a lower bound

## Contrast

### contrast of se between 0.111 and 0.334 µm: relief (brass:contrast.0)

- evidence: value relief, on the scale of 0.334 µm; channels: afm_trace (0.149)
- test: R² without intercept on odd blocks; ε 0.0002 with the predictors shifted; label in 1.00 of the draws
- uncertainty: from 0.0646 to 0.182
- state: established

### contrast of bsd_composition between 0.111 and 0.334 µm: relief (brass:contrast.1)

- evidence: value relief, on the scale of 0.334 µm; channels: afm_trace (0.119)
- test: R² without intercept on odd blocks; ε 0.0000 with the predictors shifted; label in 0.98 of the draws
- uncertainty: from 0.0372 to 0.150
- state: established

### contrast of se between 0.334 and 1.115 µm: relief (brass:contrast.2)

- evidence: value relief, on the scale of 1.11 µm; channels: afm_trace (0.101)
- test: R² without intercept on odd blocks; ε 0.0009 with the predictors shifted; label in 0.94 of the draws
- uncertainty: from -0.00633 to 0.133
- state: probable

### contrast of bsd_composition between 0.334 and 1.115 µm: relief (brass:contrast.3)

- evidence: value relief, on the scale of 1.11 µm; channels: afm_trace (0.217)
- test: R² without intercept on odd blocks; ε 0.0010 with the predictors shifted; label in 0.97 of the draws
- uncertainty: from 0.0847 to 0.292
- state: established

### contrast of se between 1.115 and 3.345 µm: undecidable (brass:contrast.4)

- evidence: value undecidable, on the scale of 3.35 µm; channels: afm_trace (0.151), eds_cube (0.101)
- test: R² without intercept on odd blocks; ε 0.0474 with the predictors shifted; label in 0.47 of the draws
- uncertainty: from -0.00257 to 0.387
- state: undecidable

### contrast of bsd_composition between 1.115 and 3.345 µm: undecidable (brass:contrast.5)

- evidence: value undecidable, on the scale of 3.35 µm; channels: afm_trace (0.0793), eds_cube (0.558)
- test: R² without intercept on odd blocks; ε 0.0691 with the predictors shifted; label in 0.52 of the draws
- uncertainty: from 0.633 to 0.821
- state: undecidable

### Not applicable: band 0.0279 to 0.111 µm (brass:contrast)

- reason: σ1 of 0.0279 µm below the height (0.0482 µm) and composition (0.4444 µm)

### contrast of se_7kv between 0.111 and 0.334 µm: relief (polymer:contrast.0)

- evidence: value relief, on the scale of 0.334 µm; channels: afm_trace (0.180)
- test: R² without intercept on odd blocks; ε 0.0011 with the predictors shifted; label in 0.95 of the draws
- uncertainty: from 0.00479 to 0.241
- state: established

### contrast of se_15kv between 0.111 and 0.334 µm: relief (polymer:contrast.1)

- evidence: value relief, on the scale of 0.334 µm; channels: afm_trace (0.102)
- test: R² without intercept on odd blocks; ε 0.0035 with the predictors shifted; label in 1.00 of the draws
- uncertainty: from 0.0320 to 0.136
- state: established

### contrast of bsd_composition between 0.111 and 0.334 µm: relief (polymer:contrast.2)

- evidence: value relief, on the scale of 0.334 µm; channels: afm_trace (0.230)
- test: R² without intercept on odd blocks; ε 0.0020 with the predictors shifted; label in 1.00 of the draws
- uncertainty: from 0.113 to 0.276
- state: established

### contrast of se_7kv between 0.334 and 1.115 µm: relief (polymer:contrast.3)

- evidence: value relief, on the scale of 1.11 µm; channels: afm_trace (0.0651)
- test: R² without intercept on odd blocks; ε 0.0023 with the predictors shifted; label in 0.78 of the draws
- uncertainty: from -0.0275 to 0.132
- state: probable

### contrast of se_15kv between 0.334 and 1.115 µm: relief (polymer:contrast.4)

- evidence: value relief, on the scale of 1.11 µm; channels: afm_trace (0.267)
- test: R² without intercept on odd blocks; ε 0.0026 with the predictors shifted; label in 1.00 of the draws
- uncertainty: from 0.151 to 0.370
- state: established

### contrast of bsd_composition between 0.334 and 1.115 µm: relief (polymer:contrast.5)

- evidence: value relief, on the scale of 1.11 µm; channels: afm_trace (0.514)
- test: R² without intercept on odd blocks; ε 0.0069 with the predictors shifted; label in 1.00 of the draws
- uncertainty: from 0.419 to 0.598
- state: established

### contrast of se_7kv between 1.115 and 3.345 µm: undecidable (polymer:contrast.6)

- evidence: value undecidable, on the scale of 3.35 µm; channels: afm_trace (-0.0199)
- test: R² without intercept on odd blocks; ε 0.0362 with the predictors shifted; label in 0.97 of the draws
- uncertainty: from -0.316 to 0.0111
- state: undecidable

### contrast of se_15kv between 1.115 and 3.345 µm: relief (polymer:contrast.7)

- evidence: value relief, on the scale of 3.35 µm; channels: afm_trace (0.114)
- test: R² without intercept on odd blocks; ε 0.0329 with the predictors shifted; label in 0.80 of the draws
- uncertainty: from -0.0695 to 0.182
- state: probable

### contrast of bsd_composition between 1.115 and 3.345 µm: relief (polymer:contrast.8)

- evidence: value relief, on the scale of 3.35 µm; channels: afm_trace (0.494)
- test: R² without intercept on odd blocks; ε 0.0549 with the predictors shifted; label in 0.98 of the draws
- uncertainty: from 0.202 to 0.660
- state: established

### Not applicable: band 0.0279 to 0.111 µm (polymer:contrast)

- reason: σ1 of 0.0279 µm below the grid (0.0400 µm) and height (0.0440 µm)

### Not applicable: composition (polymer:contrast)

- reason: the material comes from fire_stiffness, which does not measure composition

### contrast of se_60 between 0.111 and 0.334 µm: both (wire:contrast.0)

- evidence: value both, on the scale of 0.334 µm; channels: afm_60 (0.139), eds_nb_60 (0.139)
- test: R² without intercept on odd blocks; ε 0.0002 with the predictors shifted; label in 1.00 of the draws
- uncertainty: from 0.350 to 0.439
- state: established

### contrast of se_60 between 0.334 and 1.115 µm: both (wire:contrast.1)

- evidence: value both, on the scale of 1.11 µm; channels: afm_60 (0.132), eds_nb_60 (0.130)
- test: R² without intercept on odd blocks; ε 0.0199 with the predictors shifted; label in 1.00 of the draws; shared part not separable
- uncertainty: from 0.818 to 0.870
- state: established

### contrast of se_60 between 1.115 and 3.345 µm: composition (wire:contrast.2)

- evidence: value composition, on the scale of 3.35 µm; channels: afm_60 (0.0189), eds_nb_60 (0.191)
- test: R² without intercept on odd blocks; ε 0.0689 with the predictors shifted; label in 1.00 of the draws; shared part not separable
- uncertainty: from 0.805 to 0.887
- state: established

### Not applicable: band 0.0279 to 0.111 µm (wire:contrast)

- reason: σ1 of 0.0279 µm below the grid (0.0600 µm), height (0.0400 µm) and composition (0.0600 µm)

## Geometry: BSD and AFM

Evaluation criteria: agreement between BSD-predicted geometry and AFM.

### the saved height tracks the AFM between 0.0279 and 0.111 µm (brass:geometry.0)

- evidence: value 0.295, on the scale of 0.111 µm; channels: bsd_quadrants (0.0574), saved_height (0.0770)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- uncertainty: from 0.266 to 0.342
- state: established

### the saved height tracks the AFM between 0.111 and 0.334 µm (brass:geometry.1)

- evidence: value 0.599, on the scale of 0.334 µm; channels: bsd_quadrants (0.344), saved_height (0.339)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- uncertainty: from 0.554 to 0.647
- state: established

### the saved height tracks the AFM between 0.334 and 1.115 µm (brass:geometry.2)

- evidence: value 0.466, on the scale of 1.11 µm; channels: bsd_quadrants (0.182), saved_height (0.211)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- uncertainty: from 0.247 to 0.657
- state: established

### published height (brass:geometry.3)

- evidence: value saved, on the scale of 1.11 µm; channels: no published per-channel contribution
- test: highest average ratio across bands, in blocks outside the fit
- uncertainty: no published interval
- state: probable

### the saved height tracks the AFM between 0.111 and 0.334 µm (polymer:geometry.0)

- evidence: value 0.859, on the scale of 0.334 µm; channels: bsd_quadrants (0.372), saved_height (0.391)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- uncertainty: from 0.676 to 0.985
- state: established

### the saved height tracks the AFM between 0.334 and 1.115 µm (polymer:geometry.1)

- evidence: value 0.945, on the scale of 1.11 µm; channels: bsd_quadrants (0.578), saved_height (0.579)
- test: Pearson in odd blocks, outside the fit, against the ceiling √r(trace, retrace)
- uncertainty: from 0.782 to 1.03
- state: established

### published height (polymer:geometry.2)

- evidence: value saved, on the scale of 1.11 µm; channels: no published per-channel contribution
- test: highest average ratio across bands, in blocks outside the fit
- uncertainty: no published interval
- state: established

### Not applicable: band 0.0279 to 0.111 µm (polymer:geometry)

- reason: σ1 of 0.70 px, below 1 px

### relief Nb-rich − Cu on the wire (wire:geometry.0)

- evidence: value 143, on the scale of 5.00 µm; channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 105.8 to 146.5 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- uncertainty: from 133 to 155
- state: established

### relief Sn-rich − Cu on the wire (wire:geometry.1)

- evidence: value 137, on the scale of 5.00 µm; channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 99.3 to 139.0 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- uncertainty: from 126 to 149
- state: established

### relief Ta − Cu on the wire (wire:geometry.2)

- evidence: value 138, on the scale of 5.00 µm; channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 102.6 to 140.0 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- uncertainty: from 127 to 147
- state: established

### relief mixed − Cu on the wire (wire:geometry.3)

- evidence: value 111, on the scale of 5.00 µm; channels: no published per-channel contribution
- test: mean of high-pass AFM height by EDS class, in the coverage; interval from 64 block draws on the mean transform; with registration drawn jointly, from 75.2 to 108.4 nm, and Δh > 0 in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- uncertainty: from 101 to 119
- state: established

### EDS filaments × high AFM relief (Dice) (wire:geometry.4)

- evidence: value 0.800, on the scale of 0.0600 µm; channels: no published per-channel contribution
- test: pixels of EDS class Nb-rich against the high component of the two-Gaussian mixture on high-pass height in the coverage, rule fixed before the Dice and valid with D > 2.0 (D of 2.34); chance of 0.536; interval from 64 block draws on the mean transform; with registration drawn jointly, from 0.725 to 0.797, and above chance in 1.000 of the draws; AFM position checked by SE at 0.028 µm
- uncertainty: from 0.783 to 0.814
- state: established

### Not applicable: geometry from BSD (wire:geometry)

- reason: the wire has no BSD

## Features and relief

Evaluation criteria: feature detection and segmentation.

### pit in se (brass:features.0)

- evidence: value 1, on the scale of 0.0279 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### pit in afm_trace (brass:features.1)

- evidence: value 1, on the scale of 0.0482 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### scratch in afm_trace (brass:features.2)

- evidence: value 9, on the scale of 0.0482 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### region in eds_cube (brass:features.3)

- evidence: value 2, on the scale of 0.444 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### AFM noise in the band (brass:relief.0)

- evidence: value 1.08, on the scale of 1.11 µm; channels: afm_retrace (0.500), afm_trace (0.500)
- test: standard deviation of (trace − aligned retrace) ÷ √2 in the band from 0.111 to 1.11 µm, outside the pit and the border; shift (-0.05; 3.55) px; robust standard deviation of the same difference 0.53 nm; lower limit
- uncertainty: no published interval
- state: established

### notable relief (brass:relief.1)

- evidence: value 0.385, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: block RMS above 3 × noise = 3.24 nm: 99 of 257 blocks outside the pit and 32 of 32 in the pit
- uncertainty: no published interval
- state: established

### relative relief (brass:relief.2)

- evidence: value 3, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: robust z of the log RMS above 3, with the floor of 3 × noise: 3 blocks outside the pit and 22 of 32 in the pit
- uncertainty: no published interval
- state: established

### depth of pit 1 in afm_trace (brass:feature_relief.0)

- evidence: value 327, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 315.5 to 341.9 nm by the ring quartiles; the same mask on the bottom gives median 7.2 nm and maximum 10.1 nm in 11 positions; RMS of 46.95 nm in 20 blocks, 16.21 times the background
- uncertainty: from 316 to 342
- state: hypothesis

### depth of scratch 2 in afm_trace (brass:feature_relief.1)

- evidence: value 8.26, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from -37.5 to 35.0 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 13.4 nm in 22 positions; RMS of 45.04 nm in 2 blocks, 15.55 times the background
- uncertainty: from -37.5 to 35.0
- state: hypothesis

### depth of scratch 3 in afm_trace (brass:feature_relief.2)

- evidence: value 21.2, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 6.2 to 30.2 nm by the ring quartiles; the same mask on the bottom gives median 7.2 nm and maximum 11.1 nm in 17 positions; RMS of 10.31 nm in 5 blocks, 3.56 times the background
- uncertainty: from 6.22 to 30.2
- state: hypothesis

### depth of scratch 4 in afm_trace (brass:feature_relief.3)

- evidence: value 15.2, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 6.0 to 37.7 nm by the ring quartiles; the same mask on the bottom gives median 5.3 nm and maximum 10.6 nm in 22 positions; RMS of 8.46 nm in 3 blocks, 2.92 times the background
- uncertainty: from 5.96 to 37.7
- state: hypothesis

### depth of scratch 5 in afm_trace (brass:feature_relief.4)

- evidence: value 13.9, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 4.0 to 18.5 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 12.3 nm in 22 positions; RMS of 28.88 nm in 2 blocks, 9.97 times the background
- uncertainty: from 3.96 to 18.5
- state: hypothesis

### depth of scratch 6 in afm_trace (brass:feature_relief.5)

- evidence: value 13.1, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 8.9 to 16.3 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 15.0 nm in 22 positions; RMS of 3.91 nm in 3 blocks, 1.35 times the background
- uncertainty: from 8.94 to 16.3
- state: hypothesis

### depth of scratch 7 in afm_trace (brass:feature_relief.6)

- evidence: value 23.3, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 19.7 to 26.6 nm by the ring quartiles; the same mask on the bottom gives median 6.5 nm and maximum 11.8 nm in 20 positions; RMS of 5.57 nm in 3 blocks, 1.92 times the background
- uncertainty: from 19.7 to 26.6
- state: hypothesis

### depth of scratch 8 in afm_trace (brass:feature_relief.7)

- evidence: value 30.7, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 27.1 to 34.3 nm by the ring quartiles; the same mask on the bottom gives median 5.7 nm and maximum 9.6 nm in 16 positions; RMS of 6.82 nm in 9 blocks, 2.36 times the background
- uncertainty: from 27.1 to 34.3
- state: hypothesis

### depth of scratch 9 in afm_trace (brass:feature_relief.8)

- evidence: value 29.2, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 24.5 to 33.4 nm by the ring quartiles; the same mask on the bottom gives median 6.1 nm and maximum 12.7 nm in 20 positions; RMS of 4.48 nm in 2 blocks, 1.55 times the background
- uncertainty: from 24.5 to 33.4
- state: hypothesis

### depth of scratch 10 in afm_trace (brass:feature_relief.9)

- evidence: value 26.9, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 22.9 to 30.1 nm by the ring quartiles; the same mask on the bottom gives median 6.4 nm and maximum 10.1 nm in 17 positions; RMS of 5.37 nm in 4 blocks, 1.85 times the background
- uncertainty: from 22.9 to 30.1
- state: hypothesis

### scratch in afm_trace (polymer:features.0)

- evidence: value 8, on the scale of 0.0440 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### disk in fire_stiffness (polymer:features.1)

- evidence: value 43, on the scale of 0.0440 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### domain in fire_stiffness (polymer:features.2)

- evidence: value 16, on the scale of 0.0440 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### AFM noise in the band (polymer:relief.0)

- evidence: value 6.07, on the scale of 1.11 µm; channels: afm_retrace (0.500), afm_trace (0.500)
- test: standard deviation of (trace − aligned retrace) ÷ √2 in the band from 0.111 to 1.11 µm, outside the pit and the border; shift (0.05; 8.15) px; robust standard deviation of the same difference 2.34 nm; lower limit
- uncertainty: no published interval
- state: established

### notable relief (polymer:relief.1)

- evidence: value 0.0703, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: block RMS above 3 × noise = 18.21 nm: 18 of 256 blocks outside the pit and 0 of 0 in the pit
- uncertainty: no published interval
- state: established

### relative relief (polymer:relief.2)

- evidence: value 0, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: robust z of the log RMS above 3, with the floor of 3 × noise: 0 blocks outside the pit and 0 of 0 in the pit
- uncertainty: no published interval
- state: established

### depth of scratch 0 in afm_trace (polymer:feature_relief.0)

- evidence: value 2.60, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 0.6 to 6.1 nm by the ring quartiles; the same mask on the bottom gives median 5.8 nm and maximum 40.6 nm in 33 positions; RMS of 10.91 nm in 2 blocks, 2.30 times the background
- uncertainty: from 0.579 to 6.13
- state: hypothesis

### depth of scratch 1 in afm_trace (polymer:feature_relief.1)

- evidence: value 8.27, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 5.1 to 11.8 nm by the ring quartiles; the same mask on the bottom gives median 6.9 nm and maximum 22.5 nm in 32 positions; RMS of 7.28 nm in 4 blocks, 1.53 times the background
- uncertainty: from 5.07 to 11.8
- state: hypothesis

### depth of scratch 2 in afm_trace (polymer:feature_relief.2)

- evidence: value 19.3, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 15.8 to 22.7 nm by the ring quartiles; the same mask on the bottom gives median 3.8 nm and maximum 16.2 nm in 32 positions; RMS of 10.13 nm in 1 block, 2.14 times the background
- uncertainty: from 15.8 to 22.7
- state: hypothesis

### depth of scratch 3 in afm_trace (polymer:feature_relief.3)

- evidence: value 12.4, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 8.5 to 16.6 nm by the ring quartiles; the same mask on the bottom gives median 4.5 nm and maximum 14.7 nm in 33 positions; RMS of 9.85 nm in 1 block, 2.08 times the background
- uncertainty: from 8.53 to 16.6
- state: hypothesis

### depth of scratch 4 in afm_trace (polymer:feature_relief.4)

- evidence: value 24.5, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 18.2 to 31.0 nm by the ring quartiles; the same mask on the bottom gives median 5.5 nm and maximum 23.9 nm in 33 positions; RMS of 7.97 nm in 3 blocks, 1.68 times the background
- uncertainty: from 18.2 to 31.0
- state: hypothesis

### depth of scratch 5 in afm_trace (polymer:feature_relief.5)

- evidence: value 21.2, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 16.4 to 25.7 nm by the ring quartiles; the same mask on the bottom gives median 5.2 nm and maximum 15.8 nm in 33 positions; RMS of 8.66 nm in 2 blocks, 1.83 times the background
- uncertainty: from 16.4 to 25.7
- state: hypothesis

### depth of scratch 6 in afm_trace (polymer:feature_relief.6)

- evidence: value 72.5, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 66.6 to 80.1 nm by the ring quartiles; the same mask on the bottom gives median 5.3 nm and maximum 14.0 nm in 27 positions; RMS of 11.17 nm in 5 blocks, 2.36 times the background
- uncertainty: from 66.6 to 80.1
- state: hypothesis

### depth of scratch 7 in afm_trace (polymer:feature_relief.7)

- evidence: value 26.8, on the scale of 1.35 µm; channels: afm_trace (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 21.0 to 32.4 nm by the ring quartiles; the same mask on the bottom gives median 3.9 nm and maximum 17.1 nm in 32 positions; RMS of 5.89 nm in 1 block, 1.24 times the background
- uncertainty: from 21.0 to 32.4
- state: hypothesis

### scratch in afm_60 (wire:features.0)

- evidence: value 17, on the scale of 0.0400 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### filament in eds_nb_60 (wire:features.1)

- evidence: value 73, on the scale of 0.0600 µm; channels: no published per-channel contribution
- test: classical segmenter (no learned segmenter has been integrated)
- uncertainty: no published interval
- state: hypothesis

### relative relief (wire:relief.0)

- evidence: value 2, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: robust z of the log RMS above 3, without the floor of 3 × noise: 2 blocks outside the pit and 0 of 0 in the pit
- uncertainty: no published interval
- state: probable

### depth of scratch 0 in afm_60 (wire:feature_relief.0)

- evidence: value 201, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 153.0 to 226.4 nm by the ring quartiles; no null position away from the features; RMS of 63.10 nm in 3 blocks, 1.12 times the background
- uncertainty: from 153 to 226
- state: hypothesis

### depth of scratch 1 in afm_60 (wire:feature_relief.1)

- evidence: value 86.9, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 45.5 to 181.9 nm by the ring quartiles; no null position away from the features; RMS of 60.99 nm in 3 blocks, 1.08 times the background
- uncertainty: from 45.5 to 182
- state: hypothesis

### depth of scratch 2 in afm_60 (wire:feature_relief.2)

- evidence: value 203, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 167.5 to 227.3 nm by the ring quartiles; no null position away from the features; RMS of 42.07 nm in 3 blocks, 0.74 times the background
- uncertainty: from 168 to 227
- state: hypothesis

### depth of scratch 3 in afm_60 (wire:feature_relief.3)

- evidence: value 154, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 112.6 to 179.8 nm by the ring quartiles; no null position away from the features; RMS of 51.82 nm in 2 blocks, 0.92 times the background
- uncertainty: from 113 to 180
- state: hypothesis

### depth of scratch 4 in afm_60 (wire:feature_relief.4)

- evidence: value 196, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 113.9 to 220.3 nm by the ring quartiles; no null position away from the features; RMS of 54.13 nm in 3 blocks, 0.96 times the background
- uncertainty: from 114 to 220
- state: hypothesis

### depth of scratch 5 in afm_60 (wire:feature_relief.5)

- evidence: value 175, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 92.6 to 300.6 nm by the ring quartiles; no null position away from the features; RMS of 70.16 nm in 6 blocks, 1.24 times the background
- uncertainty: from 92.6 to 301
- state: hypothesis

### depth of scratch 6 in afm_60 (wire:feature_relief.6)

- evidence: value 98.3, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 31.6 to 193.1 nm by the ring quartiles; no null position away from the features; RMS of 72.30 nm in 3 blocks, 1.28 times the background
- uncertainty: from 31.6 to 193
- state: hypothesis

### depth of scratch 7 in afm_60 (wire:feature_relief.7)

- evidence: value 73.1, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 42.8 to 145.3 nm by the ring quartiles; no null position away from the features; RMS of 53.72 nm in 4 blocks, 0.95 times the background
- uncertainty: from 42.8 to 145
- state: hypothesis

### depth of scratch 8 in afm_60 (wire:feature_relief.8)

- evidence: value 205, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 103.7 to 236.2 nm by the ring quartiles; no null position away from the features; RMS of 60.72 nm in 7 blocks, 1.07 times the background
- uncertainty: from 104 to 236
- state: hypothesis

### depth of scratch 9 in afm_60 (wire:feature_relief.9)

- evidence: value 239, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 202.7 to 266.8 nm by the ring quartiles; no null position away from the features; RMS of 49.08 nm in 7 blocks, 0.87 times the background
- uncertainty: from 203 to 267
- state: hypothesis

### depth of scratch 10 in afm_60 (wire:feature_relief.10)

- evidence: value 98.6, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 26.9 to 237.1 nm by the ring quartiles; the same mask on the bottom gives median 7.2 nm and maximum 7.2 nm in 1 positions; RMS of 57.85 nm in 3 blocks, 1.02 times the background
- uncertainty: from 26.9 to 237
- state: hypothesis

### depth of scratch 11 in afm_60 (wire:feature_relief.11)

- evidence: value 168, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 57.4 to 247.6 nm by the ring quartiles; no null position away from the features; RMS of 90.62 nm in 1 block, 1.60 times the background
- uncertainty: from 57.4 to 248
- state: hypothesis

### depth of scratch 12 in afm_60 (wire:feature_relief.12)

- evidence: value 183, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 107.8 to 224.8 nm by the ring quartiles; no null position away from the features; RMS of 56.64 nm in 3 blocks, 1.00 times the background
- uncertainty: from 108 to 225
- state: hypothesis

### depth of scratch 13 in afm_60 (wire:feature_relief.13)

- evidence: value 261, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 170.0 to 297.8 nm by the ring quartiles; no null position away from the features; RMS of 67.45 nm in 5 blocks, 1.19 times the background
- uncertainty: from 170 to 298
- state: hypothesis

### depth of scratch 14 in afm_60 (wire:feature_relief.14)

- evidence: value 151, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 40.3 to 227.2 nm by the ring quartiles; no null position away from the features; RMS of 66.87 nm in 3 blocks, 1.18 times the background
- uncertainty: from 40.3 to 227
- state: hypothesis

### depth of scratch 15 in afm_60 (wire:feature_relief.15)

- evidence: value 126, on the scale of 1.35 µm; channels: afm_60 (1.00)
- test: ring median of 1.35 µm minus the median of the lowest 10% inside, from 75.8 to 213.4 nm by the ring quartiles; no null position away from the features; RMS of 78.10 nm in 1 block, 1.38 times the background
- uncertainty: from 75.8 to 213
- state: hypothesis

### Not applicable: noise (wire:relief)

- reason: afm_60: without retrace, there is no measured noise nor the rule of 3 × noise

## Response to request, plan and efficiency

Evaluation criteria: measurement plan efficiency and uncertainty report.

### request response (brass:plan.0)

- evidence: value 34, on the scale of 1.35 µm; channels: no published per-channel contribution
- test: feature: region; material: Cu-rich; relief: RMS in the band from 0.11 to 1.1 µm above the default, 3 × the AFM noise; objective: roughness; high resolution: no; budget: no limit; relief rule: 3 × noise, threshold of 3.24 nm; decided by measurement: 34 satisfy and 179 do not; 167 undecided or only by the base rate
- uncertainty: from 34 to 201
- state: undecidable

### the recommended plan reaches the targets before the full raster, and with lower Brier (brass:replay.0)

- evidence: value no winner, on the scale of 1.35 µm; channels: no published per-channel contribution
- test: cost of the plan with the tip speed kept (declared hypothesis) and repositioning of 60 s; mean Brier in [0; 5110 s], median [10%; 90%] in 20 seeds: heuristic 0.0572 [0.0502; 0.0662]; random order 0.0575 [0.0483; 0.0665]; full raster 0.0726 [0.0726; 0.0726]; raster with stopping 0.0580 [0.0518; 0.0690]; interlaced raster 0.0419 [0.0345; 0.0542]; against the full raster, the heuristic has lower Brier in 95% of the seeds, reaches F1 ≥ 0.9 earlier in 100% and both in 19 of 20 (f = 0.95); state "undecidable", because the conclusion depends on two conditions: the frame rule: with the rule of the plan on the AFM field, where a frame covers all windows, 19 of 20 seeds; on the state grid, 9 of 20; buying windows until the cost reaches the frame cost, 0 of 20; and the measurement positions: with the EDS<->SEM bridge translation shifted by 1 sigma in y, 71 of 100 seeds, against 94 of 100 without the shift; the win also only appears after afm_frame was added, a change made after seeing the number; counterfactual by cuts: no leakage; declared exemptions: "positions by the registration made with all data (position oracle)" and "each measurement lands exactly where the planner sent it"
- uncertainty: from 0.0502 to 0.0662
- state: undecidable

### the BSD order adds information (brass:replay.1)

- evidence: value no winner, on the scale of 1.35 µm; channels: no published per-channel contribution
- test: cost of the plan with the tip speed kept (declared hypothesis) and repositioning of 60 s; mean Brier in [0; 5110 s], median [10%; 90%] in 20 seeds: heuristic 0.0572 [0.0502; 0.0662]; random order 0.0575 [0.0483; 0.0665]; full raster 0.0726 [0.0726; 0.0726]; raster with stopping 0.0580 [0.0518; 0.0690]; interlaced raster 0.0419 [0.0345; 0.0542]; mean Brier of the heuristic − that of the random order, paired: -0.0002 [-0.0027; 0.0028]; the heuristic wins in 60% of the seeds; the contract criterion, "beats the random order", was not shown with the real costs; negative control: with the frame, uninformative (F1 without shuffling 0.0012 [-0.0040; 0.0060]: the plan does not use the expensive data when it buys the frame); only with windows, fails with the tip speed kept (F1 without shuffling 0.0318 [-0.0210; 0.1080]) and passes with the frequency kept (0.0869 [0.0383; 0.2327]); the F1 and the "only with windows" of the control were chosen after the number; declared exemptions: "positions by the registration made with all data (position oracle)" and "each measurement lands exactly where the planner sent it"
- uncertainty: from -0.00272 to 0.00279
- state: undecidable

### the interlaced raster reaches the targets before the other rasters, and with lower Brier (brass:replay.2)

- evidence: value wins, on the scale of 1.35 µm; channels: no published per-channel contribution
- test: cost of the plan with the tip speed kept (declared hypothesis) and repositioning of 60 s; mean Brier in [0; 5110 s], median [10%; 90%] in 20 seeds: heuristic 0.0572 [0.0502; 0.0662]; random order 0.0575 [0.0483; 0.0665]; full raster 0.0726 [0.0726; 0.0726]; raster with stopping 0.0580 [0.0518; 0.0690]; interlaced raster 0.0419 [0.0345; 0.0542]; the interlaced raster reaches F1 ≥ 0.9 earlier and with lower Brier in at least 20 of 20 seeds against each of the two rasters, with each of the 3 repositionings (f = 1.00); median until F1 ≥ 0.9: interlaced raster 680 s; full raster 2690 s; raster with stopping 1170 s; heuristic 1140 s; end: interlaced raster 1266 s; full raster 5110 s; raster with stopping 1206 s; heuristic 1153 s; ceiling "probable": the idea was born after seeing data from this sample; outside this replay: in 60 invented worlds, it beats the raster with stopping in 58 and the full raster in 56; with half the lines, the relief class is the same in 0.995 of the polymer blocks and in 0.992 of the wire ones; it does not choose regions: the gain comes from stopping on the EDS and the first pass with half the lines, and the plan with the same lines arrives before it; not covered: the drift and the repositioning between the two passes; declared exemptions: "positions by the registration made with all data (position oracle)" and "each measurement lands exactly where the planner sent it"
- uncertainty: from 0.0345 to 0.0542
- state: probable

### request response (polymer:plan.0)

- evidence: value 0, on the scale of 1.35 µm; channels: no published per-channel contribution
- test: feature: domain; material: soft; relief: no predicate; objective: stiffness; high resolution: yes; budget: no limit; relief rule: none; objective measurement with step of 0.01 µm, the tip diameter; decided by measurement: 0 satisfy and 140 do not; 116 undecided or only by the base rate
- uncertainty: from 0 to 116
- state: undecidable

### Not applicable: order from BSD (polymer:plan)

- reason: the request has no applicable relief predicate; the order is the probability of satisfying

### Not applicable: replay (polymer:replay)

- reason: the replay runs only on brass, by time choice: bringing it to this sample would cost depth on the brass

### request response (wire:plan.0)

- evidence: value 0, on the scale of 1.35 µm; channels: no published per-channel contribution
- test: feature: filament; material: Nb-rich; relief: RMS in the band from 0.11 to 1.1 µm above the rest of the field, by the relative rule: robust z of the log RMS greater than 3; objective: composition of Sn; high resolution: no; budget: no limit; relief rule: relative; decided by measurement: 0 satisfy and 385 do not; 1464 undecided or only by the base rate
- uncertainty: from 0 to 1464
- state: undecidable

### Not applicable: cost (wire:plan)

- reason: the metadata of wire do not include eds_pixel: the plan comes out without cost

### Not applicable: order from BSD (wire:plan)

- reason: wire does not have the height from the BSD; the order is the probability of satisfying

### Not applicable: replay (wire:replay)

- reason: the replay runs only on brass, by time choice: bringing it to this sample would cost depth on the brass
