# Camera-only differential calibration of the L1 projection column

## Scope and public interface

Challenge 2.4 L1 hides 18 parameters: position, Glaser field half-width and gain of four projection lenses, and position, gain and coil rotation of two image deflectors. We estimate all 18 using camera images and documented free lens/deflector controls. Upstream optics are nominal by the L1 rules. No actual-instance transfer matrix, ray array, hidden values, private endpoint or scorer residual enters fitting. We build a separate forward model from the public nominal design.

Reproducible source versions are EDMORE 82263a15a1d7be477c970e7fa24680b154ec2aea and official MLM3 Challenges 7043f1dde98d5efa0c4d75bc4a541c51acc56750. These are different repositories. The MLM3 wrapper re-exports the same core implementation; class/function identity was checked. All reported new captures use its official ColumnClient and locally served public practice jobs. No remote contest service has been tested or contacted.

## Baseline measurements and inference

The transferred baseline is preserved byte for byte. Twenty-seven frames measure signed image-deflector responses at intermediate-lens excitations 0.97, 1.00 and 1.03, using C3=0.5 and command amplitude 0.3. The full-sensor intensity centroid is distinct from a grid displacement measurement. The odd response suppresses constant image offsets; the even response enlarges the fixed component error floor of 0.03 mm per control unit. A central-crop centroid is recorded as a diagnostic, not used for fitting.

Thirteen further images use the authors' fixed reduced L1 design. The authors' strongest-FFT-peak estimator on a 256-pixel central crop measures grid scale and orientation modulo 90 degrees. We subtract a measured common anchor from both observed and own-model log-scale/orientation. This cancels common offsets, but introduces correlated anchor errors that are not fully modeled. Periodic sine/cosine angle residuals avoid a discontinuity at the 90-degree boundary. A wrong anchor frequency or harmonic remains a known failure case.

Twenty-eight of 40 images support the baseline fit. Twelve are held out at fixed settings, including intermediate excitation 1.03. They never affect optimization or uncertainty selection. Predictions come from the public nominal ray model with the candidate parameters inserted into that separate model. A normalized prior penalizes weak directions. Central finite differences use a fixed step of 0.025 public-prior standard deviations, bounds are ±2.5 prior standard deviations, and soft-L1 loss has scale 2. Optimization is capped at ten function evaluations; termination at that cap is not convergence.

## Additional known input tilt

A second path measures sensitivity to incoming angle, a quantity not recovered by interpreting single-image grid contrast as defocus. Using only our own known upstream model, fixed upper/lower beam-deflector combinations approximate ±5 mrad specimen tilt with less than 0.1 nm residual specimen translation. With specimen removed and C3=1, two projection settings (1.00 and 1.06) and two repetitions provide zero, ±x, ±y and ±x/2 images: 28 captures. Twenty zero/full-axis frames support the augmented fit. Eight half-axis frames test a new amplitude, including an independent repetition. We call the extracted quantity a tilt-to-centroid response; it is not a direct observation of the actual paraxial B matrix.

The surrogate predicts the same symmetric centroid shift using our own chief ray. The fixed per-component error floor is 2 micrometres, enlarged by twice the observed even response. Before reserved-seed evaluation, a calibration on five self-generated known models used three for calibration and two for validation. Validation RMS image-versus-chief discrepancy was 0.424 micrometres; all 16 validation components lay within ±3.92 micrometres. This small synthetic-model check does not establish parameter coverage or validity for every unknown column.

## Frozen comparison and uncertainties

The numerical protocol and source hashes were fixed before practice seeds 29 and 31 were collected. Both compared estimates report 68 captures, including all holdouts. The baseline ignores the extra 28 frames, so this comparison is an information ablation at equal collection cost; baseline deployment alone costs 40. Both use the same ten-nfev cap, but augmentation predicts more responses per call. Actual times and model-call counts are reported; this is not a CPU-time-matched benchmark. Camera collection uses one uninterrupted official-client stream, with no reset of the oracle/noise generator between feature families. Both JSONs are frozen before one official aggregate-only score call per variant. No per-parameter score or truth is used for adjustment.

A local Gauss-Newton approximation with the normalized prior supplies uncertainty diagnostics. Submitted one-sigma values have a floor of 0.85 public-prior standard deviations. This is conservative intent, not demonstrated calibration. Noise-only heldout predictive coverage and the official interval score are reported separately; neither is advertised as 95% parameter coverage. SVD weak directions and provisional coarse/not verdicts expose incomplete information. No parameter is claimed well identified by this implementation. The jury's reference identifiability is a separate evaluation.

Measured primary results, runtime, score components and weak directions are provided in the accompanying measured-results report. The baseline remains the default unless the reserved-seed evidence supports replacement. Negative outcomes are retained. Major limits are FFT harmonic ambiguity, common-anchor correlation, chief-ray versus camera model discrepancy, finite-difference instability, limited optimization and very small validation sample.

## Official sources

- https://github.com/ben-mengz/EDMORE/tree/82263a15a1d7be477c970e7fa24680b154ec2aea/challenges/column-reverse-engineering
- https://github.com/christophys/MLM3_Challenges/blob/7043f1dde98d5efa0c4d75bc4a541c51acc56750/titan_column_L1/README.md

The output contains one JSON per level/seed with all 18 [value, one-sigma] pairs, well/coarse/not verdicts and total captures. The published budget is 3000 captures per seed; ties favor fewer captures. Current work has not been submitted or published. Actual organizer URL/authentication and final reuse eligibility remain to be confirmed by the participant.

## Reserved-seed outcome (measured, official local practice)

| Seed | Baseline total / accuracy / interval | Known-tilt total / accuracy / interval |
|---|---|---|
| 29 | 0.472 / 0.440 / 0.519 | 0.458 / 0.406 / 0.535 |
| 31 | 0.405 / 0.407 / 0.401 | 0.327 / 0.268 / 0.414 |

Each JSON counts all 68 acquisitions. Mean total fell from 0.4385 to 0.3925. Half-amplitude camera prediction improved from 6.409 to 0.883 micrometres (29) and 3.704 to 1.361 micrometres (31), while official parameter accuracy fell. The augmentation is retained as a negative result and is not promoted. The default remains the 40-frame baseline. No setting or weight was changed after these evaluations. This small comparison does not establish global superiority or calibrated parameter coverage.
