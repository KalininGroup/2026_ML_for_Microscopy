# Future extension — neural-assisted observed peak selection

**Design only. Not implemented, trained or validated in 0.1.2.** Do not install new dependencies or modify the production detector to start initial experiments. Keep a frozen release, use a separate test repository/folder and leave the current results untouched.

## 1. Dataset and annotation

Save inputs by content hash and stable frame identifier. Use raw measured pixels, not screenshots or contrast-enhanced previews. Extend the existing manual revision audit into an annotation table, e.g.:

```text
dataset_id, crystal_or_acquisition_group, image_sha256, frame,
x_px, y_px, label, centroid_uncertainty_px, snr, review_status,
reviewer_id, review_revision, exclusion_reason, metadata_ref
```

Labels: observed_peak, confirmed_background_or_artifact, overlap_or_saturation, uncertain/unreviewed. Record candidate provenance. Manual acceptance proves a local fit passed a gate, not correct HKL or an independent peak label. Exclusions and fit failures can have many causes; they must not be blindly mapped to negatives. Obtain independent review, adjudicate ambiguities, preserve masked uncertain areas. Record voltage, calibration, detector response, precession angle, thickness proxy, frame/crystal/scan grouping and sample material. Need independent tilt-related orientation/HKL truth if evaluating actual A/C correctness.

Design the training set with independent train/validation/test groups; no augmented or symmetry-related copy of a held-out pattern in training. Stratify weak, isolated, overlapping and saturated signals. Synthetic PED images with modeled dynamical intensities and realistic detector response can supply known simulated labels; keep simulated and real evaluation separate. The 664 TIFFs are an initial corpus, not proof of enough independent training groups.

## 2. Candidate-generation model

Start with a lightweight U-Net-like CNN/heatmap (full-resolution localization, class-imbalanced detection). Optional offset and variance heads allow subpixel coordinate proposals and uncertainty estimation. The report defines a masked weighted binary classification loss plus a positive-only localization loss. Train offline (proposed PyTorch; GPU optional for training/inference benchmarking). Input normalization and filters are for feature extraction; retain raw values untouched for measurement.

- Baseline: present difference-of-Gaussians detector and bounded local Gaussian fit.
- Candidate model: heatmap on raw/normalized features; nonmaximum suppression; optional offset and confidence.
- Hybrid: union of learned and classical candidate positions, deduplicated, then mandatory original-pixel measurement and quality validation.
- Do not generate a replacement diffraction image or overwrite measured intensities. Do not use a confident network prediction as a measurement or HKL.

Suggested **future** interface (illustrative, not existing API):

```python
# Proposed interface for an optional backend
proposals = model.predict(raw_frame, detector_mask, instrument_metadata)
# Each proposal = {x_px, y_px, p_peak, uncertainty_px, model_hash}
# Merge measured-location proposals with the classical detector output.
# The existing manual_peak()/fit_peak() routines in peaks.py
# (or independently validated replacements) must remeasure raw pixels,
# reject poor fits/duplicates/beam/edge locations, and preserve source IDs.
# Only accepted measured peaks enter analyze_peaks() in pipeline.py.
```

Train and package a checkpoint only after evaluation. Version input preprocessing, inference threshold, model hash and expected instrument domain. Log candidate origin (classical/learned/manual), coordinate and actual fit outcomes. Preserve automatic CSV + manual revision audit. Offer opt-in model backend and safe fallback to classical detector. No online self-training on unreviewed predictions.

## 3. Validation ladder

| Gate | Comparison | Required measurements |
|---|---|---|
| Detection | Classical vs learned vs hybrid on reviewed blind frames | Precision, recall, F1; weak-peak recall by SNR; false candidates/frame, overlap/saturation errors |
| Localization | Identical labeled peaks | RMSE, median/95th percentile error in px, uncertainty calibration/coverage |
| Integration | Same raw pixels & comparable apertures | Intensity bias/repeatability; no pixel fabrication |
| Indexing | Identical CIF/metadata/assignment settings; same original evaluated cohort | Held-out position RMS, match coverage, false assignments where reference exists |
| A/C discrimination | Frozen branch criterion and independent orientation labels | Correct/wrong/unresolved, selective error and coverage; grouped resampling intervals |
| Deployment | Same hardware and model budget | Runtime, memory, failure handling; reproducible model manifest |

Freeze the test set, annotation protocol, acceptable false-positive budget and minimum useful gains before tuning. Use confidence calibrated on validation groups; reject out-of-domain data and abstain when geometry/intensity is insufficient. Do not interpret detection probability as branch correctness. Train a branch classifier only if independent A/B labels and a symmetry-consistent reference convention exist. Consider an optional reliability head for measured-spot quality later, with bounded weights selected from training/validation only; never select reserved observations according to their A/B outcome.

## 4. Published starting points

- Liu et al., BraggNN (X-ray peak localization), IUCrJ 9 (2022), https://doi.org/10.1107/S2052252521011258. Not a PED ambiguity validation.
- Munshi et al., FCU-Net (electron diffraction / multiple scattering), npj Computational Materials 8 (2022), https://doi.org/10.1038/s41524-022-00939-9.
- Genc & Silverstein, neural object detection for 4D-STEM (ICCV Workshops, 2025), https://arxiv.org/abs/2506.04477.
- Ronneberger et al., U-Net, MICCAI (2015), https://doi.org/10.1007/978-3-319-24574-4_28.

These motivate the architecture; none demonstrates performance on these aspirin PED patterns. See the separately delivered Overleaf report for equations, a term-by-term design and the evidence boundaries.
