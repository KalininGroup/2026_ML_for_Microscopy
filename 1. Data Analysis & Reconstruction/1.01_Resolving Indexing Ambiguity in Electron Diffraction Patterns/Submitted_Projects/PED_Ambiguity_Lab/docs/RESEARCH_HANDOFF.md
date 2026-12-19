# Research handoff — PED Ambiguity Lab 0.1.2

**Scope:** historical stages 1–28 and portable review/display updates. No trained network in this release. The application and the historic analysis are distinct.

## What was done and why

| Workstream | Purpose and observed result |
|---|---|
| Detection and subpixel fitting | Locate measured diffraction peaks with noninteger coordinates; improve localization and reproducibility. A centroid estimate is not improved physical detector resolution. |
| One-to-one assignment, detector calibration, orientation and metric stress | Test which reciprocal lattice projection is consistent. Geometry alone returned no robust new A/C preference (stage 19: 0/155). |
| Distance graph and PCA | Combine measured geometric descriptors and compare synthetic control classes. Pair distances are correlated. Hybrid PCA improved moderate-noise simulated classification (56.30% geometry-only vs 94.29% hybrid); experimental correctness was not established. |
| Observed intensity and dynamical PED | Compare two local HKL hypotheses while allowing thickness, orientation and scale to vary. Stage 28 added three conditional pattern preferences / 84 original quality-passed inequivalent observations after stability checks. |
| Weak-peak recovery and cross-pattern correlation | Search actual measured signal and exploit repeated observed HKLs. Stage 26 retained one additional preference; stage 27 added none. No missing reflection was treated as an observed signal. |
| Portable interface | TIFF/ZIP/BLO + CIF + experimental metadata; per-pattern candidate indexing and conservative abstention, result plots and exports. |
| Manual review and image enhancement | Permit selection/deselection of automatic spots and measured additions from raw pixels; inspect weak signals while preserving the original measurement and audit. Lower fit RMS is not proof of resolved ambiguity. |

## Quantitative result and limits

- 664 original patterns; 155 original ambiguity candidates; 1,890 original inequivalent measured HKL pairs.
- Stage 28: 126 evaluable cached profiles, 110 with all reserved-observation folds. Three new conditional choices (209 B, 429 B, 591 A).
- Cumulative history: 29 patterns / 554 measured original inequivalent observations (29.31% coverage) versus 26 / 470 (24.87%) before the final stage. Seven of the previous 26 were inconclusive when re-tested by the new criterion; 19 reproduced, none robustly reversed.
- 1,336 observations outside the cumulative conditional evidence count; **zero independently verified labels**. This is not accuracy or a comparison against ASTAR.
- Portable Frame 1 manual review (user screenshot): five exclusions, seven proposals, five measured additions and two rejected; 59 active and 36 matches before/after. Position RMS A/B: 1.272/1.298 → 1.210/1.228 px; log-intensity RMS A/B: 2.366/2.359 → 2.147/2.221. Both unresolved. Different active sets; A/B may be relabeled by orientation fitting; no independent validation.

## What is needed next

1. Confirm true experimental calibration, accelerating voltage, detector geometry and intensity response, and obtain independently determined reference orientations or registered tilt series.
2. Preserve the current baseline and collect annotated real peak/noise examples, especially weak peaks, overlaps, diffuse background, artifacts and saturation. Never treat an unreviewed location or a rejected fit as a confirmed negative.
3. Build a separate small CNN proposal/selection experiment; compare with the frozen classical detector on withheld crystal/acquisition groups.
4. Keep quantitative raw-pixel fitting and physical A/B checks mandatory. Assess false-positive budget and localization uncertainty, not just more detections or lower residual.
5. Extend the intensity model and validate sample-dependent distortion/strain separately. Confirm real BLO support and Windows operation, and compare against a reference using identical observed cohorts and independently known outcomes.

See [NEURAL_ROADMAP.md](NEURAL_ROADMAP.md) for a proposed interface and staged validation; see [PED_Ambiguity_Judges_Summary.pdf](PED_Ambiguity_Judges_Summary.pdf) for the two-page submission. The extended report is separate.

## Release boundary

No executable code changed in this documentation revision. The original automatic results, prior manual revisions and reproducibility archive remain unchanged. This is a private research handoff. This image-free code submission candidate omits the extended technical manuscript, raw TIFF/BLO, original real CIF, private input snapshots and model weights. Confirm rights for public release of code and aggregate results. Confirm software ownership/license, author details and data permissions before uploading publicly.
