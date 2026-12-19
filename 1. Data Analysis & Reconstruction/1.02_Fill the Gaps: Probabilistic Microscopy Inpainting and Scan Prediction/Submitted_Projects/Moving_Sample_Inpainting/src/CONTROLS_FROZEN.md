# Control battery, frozen 2026-12-17 19:29 EST

Written before any method was run on the real SICM frames. Only data-shape
facts were known at this point: 391 PNG frames, 200x300 uint16, every frame
stretched to 0..65535, 7 sessions, 500 s cadence, rows are the scan lines,
198 TIFF frames with no timestamps and no overlap with the PNG set.

Implemented in `src/controls.py`. Pass/fail criteria below are the ones the
script enforces; the script prints counts and denominators and its verdict is
computed from the measured numbers, not printed unconditionally.

## P1 Plant: recover a known surface through the full production path
Synthetic sequence: smooth random field (Gaussian-filtered white noise,
known correlation length), translated by a known integer shift per frame,
times a known gain, plus a known offset, plus known Gaussian noise sigma.
Written to 16-bit PNG with the same per-frame 0..65535 stretch the real
exporter uses, then read back with the production reader and pushed through
the production reconstructor.
Pass: on `lines_regular` with 50 % rows missing, the Kalman reconstruction's
RMSE on missing pixels is below 2x the planted noise sigma, and the fitted
gain/offset recover the planted gain/offset to within 5 %.

## P2 Plant: gain/offset estimator at awkward corners
Gain in {0.5, 1.0, 2.0}, offset in {-0.2, 0, +0.3} of range.
Pass: every fitted (a, b) within 5 % of planted, all 9 corners.

## C1 Corruption: wrong previous frame (cross-session swap)
Replace the previous frame by a frame from another session.
Pass: the temporal gain over the spatial-only baseline disappears (Kalman
RMSE no longer beats biharmonic by more than 2 %) and the mean predicted
sigma grows by at least 20 %.

## C2 Corruption: mask polarity flip
Feed the reconstructor the complement of the mask.
Pass: the metric on "missing" pixels degrades by at least 5x, i.e. a flip
cannot pass unnoticed.

## C3 Corruption: row shuffle of the previous frame
Pass: temporal gain disappears, as C1.

## N1 Null: zero innovation
If the current frame equals a*prev+b exactly on all pixels, the Kalman
posterior must equal that prior exactly (max abs difference < 1e-6) and the
RMSE on missing pixels must be exactly 0 (< 1e-6).

## N2 Null: full measurement
If the mask leaves nothing missing, the reconstruction must equal the input
exactly (max abs difference < 1e-6) and the metric set must be computed over
n = 0 missing pixels and reported as such, not silently as 0 error.

## N3 Null: identity of the metric code
MSE/PSNR/SSIM/correlation of an array against itself must give
MSE = 0, PSNR = inf, SSIM = 1, r = 1.

## F1 Each control is watched to fail
Every check above is run once with its input deliberately broken in the
direction it is supposed to catch, and the script asserts the check fires.
Recorded in `results/controls.json` as `mutation_fired`.

## Standing order
If any control fires on the real frames, stop and diagnose before any
further run. Do not widen a tolerance to make a control pass.

## Held-out discipline
Dev sessions: 2020-06-04, 06-05, 06-09, 06-10, 06-11.
Held-out sessions: 2020-06-16, 2020-06-17 (57 frames), touched once, after
every parameter (sigma model coefficients, conformal quantiles, smoothing
widths, method choice) is frozen from dev.
TIFF set: no timestamps, so spatial-only unseen-data test, no temporal method.

## Amendment 19:33 EST, after the first battery run (before any real frame was used)
Two controls fired on the plant. Root causes, both faults in the controls or
the method, neither fixed by widening a tolerance:

- **C2 was the wrong test.** With a flipped mask the reconstructor is handed
  the pixels it is asked to predict, so RMSE on them came back exactly 0.0,
  which my criterion read as "better". A flip is detectable, but by collapse,
  not by degradation. C2 is replaced by two checks: **C2a no leakage** (change
  the truth inside the gap, the reconstruction must be bit-identical;
  mutation: a deliberately leaky reconstructor must fail it) and **C2b
  polarity collapse** (a flipped mask must drive RMSE below a fifth of the
  honest RMSE, so it cannot pass unnoticed).

- **C1 could not fire, because the plant never exercised the temporal path.**
  On the planted surface (correlation length 8 px) with every second row
  measured, spatial interpolation is already near-perfect, so the previous
  frame adds nothing: gain with the correct previous frame was -0.097, i.e.
  the temporal prior *hurt*. An unfaithful plant, caught by the control.
  Fix: the plant is run in two regimes, smooth (correlation length 8 px, row
  spacing well inside it) and fine (correlation length 2 px, structure below
  the measured row spacing). C1 is asserted in the fine regime, where a
  correct previous frame does help.

- **Method change forced by that finding:** because the temporal prior can hurt
  when the sample is smooth and densely sampled, the production method is
  **gated**. The blend weight between the prior-based route and the
  spatial-only route is chosen per frame from an inner hold-out of *measured*
  rows or pixels, using no held-out data. New control **G1**: on the smooth
  plant the gate must pick a prior weight below 0.5, on the fine plant above
  0.5.
