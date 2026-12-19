# Protocol · the figures and tables the challenge lead asked for

16 December 2026 · Same Sites 47336ee · Private · Written before the new renders and before any per-frame count was read

The challenge lead asked for a failure example, the per-image measurement trade-off, a simulation control plot, and an account of whether the warnings work without reference labels. Most numbers exist in pooled form. This fixes the choices that could otherwise be made after looking.

## 1 · Simulation control

**New renders.** Whole-column (Ti and O together) shifts of ±5 and ±20 pm. Same optics, amplitudes (`physics-118/amplitudes.primary.json`), seeds 118001 to 118004 and four configurations per block as the thermal study. Static renders of the same four scenes are added. `physics-118` is imported and not edited. Outputs stay in this folder.

**Reproduction first.** The wrapper re-renders the saved +10 pm whole-column scene with seed 118001. It must match the saved planes within 10⁻⁶ or nothing new counts.

**Plot.** Recovered against imposed displacement at 5, 10 and 20 pm, for Ti only and for Ti and O together, with the line of ideal agreement. Recovered is half the difference between the +d and −d readings, so it is a pair value. One panel for each thickness that passed every registered gate: 3.1, 6.2 and 18.7 nm. Points are the mean of four blocks with a 95% interval (t = 3.182). The archived static 3.1 nm values are drawn in the first panel. All eight thicknesses go in a table.

**Expected.** The whole-column gain lies within 0.05 of 1 at 5 and 20 pm at every thickness, as it did at 10 pm. A miss is reported as a failed control beside the plot.

**Conditions to state.** 200 keV, 22 mrad convergence, HAADF 60 to 110 mrad, Lobato potentials, no aberrations, no source size, no noise, SrTiO₃ along [001], frozen phonons with Jauch and Reehuis amplitudes, four configurations per block. Ti-only gains read 0.02 to 0.05 higher at 16 configurations.

## 2 · Failure example

Three arms on the ten experimental frames: raw, the starter's smoothing pipeline, and the Gaussian filter applied before scaling. Detections are the sealed ones in `denoisers-118`.

- **Frame**: the one with the most returned spacings, meaning reference spacings measurable raw, lost in the starter arm and measurable when filtering first. Ties go to the lowest index.
- **Crop**: the 96 × 96 px window, on an 8 px grid, holding the most returned spacing midpoints. Ties go to the smallest row, then column.
- **Marks**: spacings kept in all three, lost in both smoothed arms, returned, and gained.
- **Explanation**: for each reference column in the frame, the peak height of the processed image in each smoothed arm against the 0.25 cutoff.

**Nesting check.** A Gaussian filter commutes with the linear scaling, so the two orders should differ only in the effective cutoff. For every image in every cohort, count how many starter-arm detections appear at identical coordinates in the filtered-first arm and the reverse.

## 3 · Per-image trade-off

For each of the ten frames and each of the three arms: reference spacings measurable out of the frame's total, agreement with fitted references on the spacings measurable in all three arms, and the starter's precision, recall, F1, missing and extra columns. The three-arm shared set is a new denominator beside the archived 450 and the five-arm 442, and is labelled.

Recovered spacings count as an improvement only if precision and extra detections are not worse than in the starter arm. This is described, with no threshold, since ten frames cannot support one.

## 4 · Warnings without labels

No new scoring. Numbers are read by code from `trust-118/shipped.json`. A failure is a spacing measurable raw that loses an endpoint after the starter's smoothing. For each cohort: failures, warnings raised, failures caught, failures missed, false alarms, and what warning on everything would give.

Stated with it: the tool reads images only; it was fitted on losses from the starter's order of operations; it gives no warning for a spacing that is kept but displaced.

## Unchanged

The starter comparison is reported as the starter ships it. The filtered-first arm is reported separately. No archived file is edited.
