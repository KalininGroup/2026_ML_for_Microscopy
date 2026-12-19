# Frozen control battery (written 2026-12-17 20:37 EST, before any real-pair registration)

Engine under test: `src/micro_reg.py::register_similarity` (MIND descriptor + masked
normalised cross-correlation, exhaustive grid over mirror x rotation x scale, FFT over
translation). Production entry point for every control is the same function the real
pairs will call.

## P. Plants (synthetic "other modality" from a real SXT image)
Source image: one cryoSXT mosaic (slab 10), never the pair it is later matched to.
A plant is made by: crop a sub-field -> apply a KNOWN similarity transform
(mirror m, rotation theta, scale s, translation t) -> apply a NON-MONOTONIC intensity
remap (sin-based, so intensity correlation is destroyed) -> blur -> add vertical stripe
artefact -> add dark contamination blobs -> add Gaussian noise -> crop to a partial
field of view -> zero-border mask.

- P1 (n = 40 trials): theta in [-180,180), s in [0.5, 2.0], mirror random.
  PASS if median translation error <= 2.0 fixed-grid px AND median |theta| error <= 1.5 deg
  AND median relative scale error <= 2 %.
- P2 (n = 20): awkward corner - partial field of view (only 45 % of the moving image
  overlaps the fixed one) at the same tolerance x2.
- P3 (n = 20): noise sweep, SNR from 8 down to 0.5. Report recovery vs SNR; no pass/fail,
  this maps the operating range.

## C. Corruptions (one at a time, clean twin alongside)
- C1 scrambled moving image (16x16 block shuffle) -> reliability must FAIL.
- C2 pure Gaussian noise as moving image -> reliability must FAIL.
- C3 moving image taken from a DIFFERENT slab (wrong-pair test) -> reliability must FAIL.
- C4 clean twin (the matching plant, uncorrupted) -> reliability must PASS.
Each corruption is run with the identical call; only the input changes.

## N. Nulls
- N1 identity: register an image against itself through the full path.
  Must return mirror 0, theta 0.000 deg, scale 1.000, translation (0,0) EXACTLY on the grid,
  and the maximum possible descriptor NCC.
- N2 known pure translation of an identical image by an integer vector ->
  must return that vector exactly.

## Reliability score and its thresholds (fixed NOW, before real data)
`reliability = {psr, margin, quad_rms}` where
- psr = (peak - mean_offpeak) / std_offpeak on the best translation surface,
  off-peak = everything outside a 5-px radius of the peak;
- margin = best grid score / best score among grid points more than 10 deg or 10 % scale away;
- quad_rms = RMS over the 4 quadrants of the moving image of the distance (fixed-grid px)
  between the translation each quadrant implies and the full-image translation.
VERDICT = PASS iff psr >= 6.0 AND margin >= 1.05 AND quad_rms <= 12.0 px.
These three numbers are chosen from the plant/corruption battery and are NOT changed
after real data is opened. If a real pair fails, it is reported as a failure.

## Independence
- The planted ground truth is written down before the data is generated from it
  (construction, not re-running the engine).
- The MI baseline (SimpleITK Mattes mutual information) is a separate implementation,
  given the same masks and the same multi-start grid, and shares no code with the engine
  beyond image loading.

---

## Amendment, 21:35 EST — written after the frozen battery had been run

The frozen battery above tests one task: recover a similarity transform when
rotation and scale are *searched*. It was run and it FAILED (P1 median corner
error 102 px, n = 24; C4 clean twin 0/6 PASS; see results/plants_summary.json).

Diagnosis showed the failure is in the search, not the measure: scored at the
true pose the same images give 0.79 px. Experiment P0 (src/run_translation.py)
was then added to test the measure alone, with the pose given.

**P0 was designed after the P1 results were seen, and it is therefore a weaker
control than the frozen battery.** It is reported as a separate task, not as a
pass of P1. Three things limit how much the peeking could have flattered it:
the planted ground truth is still constructed before each trial and
independently of the engine; the pass criterion carried over unchanged from P1
(corner error <= 2 px); and the corruption controls C1-C4 were carried over
unchanged and still fire (0/15 correct for scrambled, pure-noise and wrong-slab
inputs; 15/15 for the clean twin).

The reliability thresholds (PSR >= 6.0, margin >= 1.05, quad_rms <= 12 px) were
NOT changed, and they reject every trial in P0 including the correct ones. That
is recorded as a failure of the frozen rule, not repaired.

The cross-slab matrix was run at 21:49 EST (results/crossslab.json, n = 9
cells): the matching mosaic wins 0 of 3 rows, so on real data the method is not
keying on the specimen. One frozen item was not run for lack of time: the
awkward-corner noise sweep P3 at the global search setting.
