# v4 frozen-method tests: new microscopes and a realistic cost model

Written and committed on 2026-12-16, after the v4 results (commit 7333ecb) and before any
of the runs below. Nothing in the v4 method changes: same code, flags, seeds, decision
defaults and selection (arm C). These are tests of the method as frozen.

## Test 1: the held-out specimen imaged by other microscopes

**Question.** Does the frozen v4 keep its accuracy and its accept/abstain behaviour when
the held-out specimen is imaged by microscopes and voltages it has never seen?

**Data.** The full HCCI archive (Zenodo 21931379) holds 137 acquisition groups of the same
12 regions: Helios NanoLab, Helios G4 PFIB CXe, Zeiss Gemini and VEGA3 XMH, at 5, 10 and
20 kV, all registered onto the Helios NanoLab frame with one shared mask
(`prepare_full.py`, `results_v3/extras_index.json`). v4 never trained, calibrated or
selected on any of them: v4 trains on the starter crops only.

- In each fold, the fold's final models measure every group of the held-out specimen.
- **Primary set:** the 125 groups that are not Helios NanoLab at 10 kV, measured on the
  starter's own test crop of that region (`crop_yxhw` in the starter index; after the
  2×2 pooling the crop is at most one full-resolution pixel off). The reference is the
  shared mask on that crop, so only the instrument and voltage change.
- **Secondary set:** the same groups as full frames (cropped to a multiple of 32 px at
  half resolution for the network), so the field of view changes too. The 12 Helios
  NanoLab 10 kV groups are reported separately (they contain the starter test crops).

**Model.** v4 arm C exactly as committed (`run_v4.slurm`, seeds 0–4). Model weights were
not saved in the v4 runs, so arm C is retrained with the same code and seeds. The rerun's
starter-crop results are reported next to the original v4 numbers; GPU arithmetic is not
bit-reproducible, so small differences are expected. Arm B is rerun the same way as a
secondary result only; it cannot change the recommendation.

**Decision layer.** `decision_v4.py` unchanged: error model and view ratios fitted on the
rerun's training cross-fit rows of each fold, S_TAU 4, A/W 0.2, U_MIN 0.5, λ = 0.01 as
the headline. A view a group lacks cannot be bought. Cost of a view = its recorded dwell
time in the dataset metadata × 1,048,576 px, relative to that group's BSE-low image.

**Metrics (reported in full, per microscope and pooled).**
- MAE of fixed view sets: BSE low; BSE low + SE low; all four views.
- Stop rule at 5, 7.5 and 10 pp: groups accepted, wrong stops (|error| > tolerance),
  share of accepted within tolerance, MAE of accepted, mean relative cost.
- Spearman correlation between seed spread and error.

**Criterion fixed in advance.** The rule accepts only when it predicts at least an 80 %
chance of being within tolerance. It holds on new microscopes if, in the primary set at
10 pp, at least 80 % of accepted groups are within 10 pp. Below that, the result is
reported as a failure of the method on new instruments, with no change to the method.

## Test 2: does a realistic acquisition overhead change any decision?

The challenge's cost is dwell × pixels. A real acquisition also spends time on things
that do not scale with dwell (switching detector, refocusing, scan settling, saving).
The dataset records only dwell, so this is a sensitivity test, not a measurement.

- Cost of an image = dwell × 1,048,576 px (seconds) + overhead o, with
  o ∈ {0, 0.5, 1, 2, 5, 10} s per image, the first BSE-low image included.
- λ stays 0.01 per unit of the region's BSE-low cost (now including o).
- Run on the original v4 C ensemble (starter crops). Report, for each o and each
  tolerance: accepted, wrong stops, MAE of accepted, mean time per region in seconds,
  and how many regions' decisions (final view set or accept/abstain) differ from o = 0.

## What does not change

No model, threshold, prior, λ or selection is changed after these results. Anything
added later is labelled exploratory.
