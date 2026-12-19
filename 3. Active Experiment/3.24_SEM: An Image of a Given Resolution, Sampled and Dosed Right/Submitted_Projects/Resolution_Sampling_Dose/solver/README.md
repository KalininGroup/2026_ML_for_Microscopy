# S1 solver (GeminiSEM 500: SEM twin or challenge harness, gold on carbon): S1-a, S1-b, S1-c

Goal (MLM3_Challenges/sem_resolution_dose): the last grabbed frame (the task's store) must have probe d50 <= target,
pixel size in [target / 3, target / 2], Au/C contrast-to-noise >= 5 and the task's EHT. Score = 1 / (1 + t / 60 s).

| task | EHT | target | store | final pixel | final scan rate (safe / fast) | focus stages (pixel, d) |
|---|---|---|---|---|---|---|
| S1-a | 15 kV | 2 nm | 1024 * 768 | 0.9 nm | 3 (0.44 s) / 2 (0.25 s) | (10 nm, 5 um), (3 nm, 1.5 um), (1 nm, 0.3 um) |
| S1-b | 5 kV | 4 nm | 1024 * 768 | 1.8 nm | 2 (0.25 s) / 1 (0.15 s) | (15 nm, 5 um), (4.5 nm, 1.5 um), (1.5 nm, 0.4 um) |
| S1-c | 15 kV | 10 nm | 2048 * 1536 | 4.5 nm | 2 (0.84 s) / 1 (0.49 s) | (10 nm, 5 um), (3 nm, 1.5 um) |

The fast rate is used only when the image estimate of the CNR says it still reaches 7 (see "Final scan rates").

The final pixel is 0.45 x target. `solve(session, task=None)` takes the task from the argument or `session.task`,
reads target, EHT and store from `S1_TASKS`, and takes everything else from two tables in `s1_solver.py`:
`EHT_CAL` (per-EHT calibrations: convergence angle, J_STIG, J_AP, G_SA) and `TASK_CFG` (stages, convergence
thresholds of the finest stage, final pixel and safe scan rate, stigmator step clip). The finest stage repeats (at most 3
more times) until converged: |df| / |A| / aperture < 50 nm / 0.06 um / 1 % (S1-a), 60 nm / 0.08 um / 1 % (S1-b),
200 nm / 0.2 um / 2 % (S1-c). Once the gain is calibrated the test is made on the residual after the correction of that
pair (already applied): a measured |df| or |A| up to 1.5 x the threshold passes, because the calibrated correction
removes at least half of it (`CONV_POST`). Stigmator centring (3 nm pixels, +-3 %) runs after stage 1 in all three
tasks; a second centring pair is taken only if the first correction was > 40 %.

## Run

Option A, the SEM twin (default; it must answer on 127.0.0.1:8300; one seed at a time, it is one shared instrument):

    python -X utf8 solver/s1_solver.py --task S1-b --seed 3

Option B, the in-process challenge harness (15-50 s of wall time per run; its clock is its own instrument clock):

    python -X utf8 solver/s1_solver.py --task S1-b --seed 3 --backend harness

`--backend` only selects the session; `solve()` never looks at the backend. Everything that differs between the two
instruments is handled from what the SmartSEM calls return (read-backs, refused Sets) and from the images.

stdout is one JSON line, the result of `score_s1` plus the final settings. `--verbose` writes the per-stage
estimates to stderr. The final frame is saved to `runs/s1_final_<task>_seed<N>.tif`. From Python:
`solve(session, task=None) -> dict`.

## Method (only SmartSEM Get / Set / Execute / Grab and images)

1. **Defined state.** The solver reads every control back and sets what it relies on, but only if the read-back
   differs (a Set costs instrument time: on the harness the aperture costs 1 s, the detector and high-current mode
   0.5 s each, WD and stigmators 0.05 s per Set): InLens, 20 um aperture (DP_APERTURE 0), high-current mode, scan
   rotation off and 0 deg, store 512 * 384, scan rate 1; contrast 47 / brightness 50 and beam shift 0 only if the
   instrument has them. It starts from the read-back AP_WD, AP_STIG_X/Y and, when present, AP_APERTURE_ALIGN_X/Y and
   AP_STIG_ALIGN_X/Y. Nothing assumes zero, so leftover state does not matter (`open_session` does not reset it).
2. **Optional controls (decided once, at setup, from the read-backs).** A control whose read-back is None (error code)
   or whose Set is refused is absent. Without AP_APERTURE_ALIGN_X/Y the aperture estimate (phase correlation) and
   correction are skipped and the aperture residual is left out of the convergence test; without AP_STIG_ALIGN_X/Y the
   stigmator-wobble pair is not taken at all; AP_CONTRAST / AP_BRIGHTNESS / AP_BEAMSHIFT are not set. The harness has
   none of these (and no aperture misalignment or stigmator-centring error); the twin has all of them.
   A Set that is refused later (e.g. AP_STIG_ALIGN in the centring) switches that correction off without a crash.
3. **Focus / stigmation / aperture (focus wobble pairs).** Two 512 * 384 frames at AP_WD + d and AP_WD - d. For a
   Gaussian PSF the specimen cancels in the log ratio of the power spectra. A weighted linear fit
   (`blurfit.blur_difference`) gives the defocus and the astigmatism vector in units of the nominal convergence angle
   (`raw`), the fit chi2 per degree of freedom, and the phase correlation of the pair (`blurfit.image_shift`) the
   image shift with focus (aperture misalignment). Stages are (pixel, d) = (10 nm, 5 um), (3 nm, 1.5 um), (1 nm, 0.3 um).
   AP_WD is set only when needed: the next pair sets wd +- d itself (one WD Set less per pair).
4. **In-run gain calibration** (next section): the first stage is repeated until the gain g is known; after that every
   defocus and astigmatism estimate is raw / g and 0.85 of the defocus, 0.8 of the astigmatism are removed per step.
   The finest stage repeats (at most 3 more times) until |df| < 50 nm, |A| < 0.06 um and the aperture residual is
   < 1 % (S1-a). After 10 nm pixels the aperture is corrected whenever the estimate is > 2 %, and > 0.5 % at the
   fine stages.
5. **Stigmator centring (stigmator wobble), after the 3 nm stage, only when AP_STIG_ALIGN exists.** Two frames at fixed
   WD, 3 nm pixels, stigmators at stig + (3, 3) % and stig - (3, 3) %. An off-centre stigmator moves the image by
   kq * stig * (centring error). The two blurs are symmetric (real OTFs), so they do not move the phase-correlation
   peak, and the shift of the pair is G_SA @ q * 2 delta. AP_STIG_ALIGN -= G_SA^-1 @ shift / (2 delta), then the
   stigmators are restored. A second pair is taken only if the first correction was > 40 %. A 20 % correction left
   < 0.05 % in every logged recheck, so the response is linear. Without this step the
   final-image shift on the twin is up to ~200 nm, which mixes gold and carbon in the scorer's material map (CNR ~0).
6. **Final frame.** The task's store and final pixel (mag = 1003.4 mm / (store width * pixel)) and scan rate (see
   "Final scan rates").

## In-run gain calibration

The pair estimate is raw = g * (AP_WD - true WD), with g = kappa_true / kappa_nominal, kappa = (alpha/2)^2 4 d / px^2
and alpha the per-EHT starting value (6.36 mrad at 15 kV, 9.08 mrad at 5 kV). g absorbs a different convergence angle
and a non-Gaussian probe. On the harness the convergence angle is 7.79 / 9.73 mrad and its wave-optical probe reads
differently again, so g is ~1.6-1.75 at 15 kV: with the fixed alpha every estimate was 1.5-2 x too large and the
astigmatism loop overshot and flipped sign each round (S1-a seed 1 failed, S1-c seeds 1 and 5 ended at 5.9 / 4.4 nm).

Variant chosen: two consecutive pairs of the same stage with a known WD step s between them (the solver's own step):
g = (raw1 - raw2) / s. This is variant (b) of the design (explicit known offset), but the offset is the first
stage's own focus step, so the calibration pair is also the second focus measurement of that stage. Variant (a)
(df2 / df1 = 1 - g across stages) was rejected: the response slope differs between stages on the harness (~1.7 at
10 nm pixels, ~1.0 at 1 nm pixels, `diag_gain3.py`), and the second measurement after a nominal-gain step is often
outside the linear range. The 3-frame curvature (D(+,0) - D(0,-), independent of the defocus) was tested too: stable on
the twin (0.84-0.95) but 0.7-2.0 on the harness, so not used.

Guards (all from the images):
- Both pairs inside the calibration range |raw| <= 0.6 d (the response saturates from ~0.7 d at 5 kV on the harness,
  from ~1.1 d at 15 kV; `diag_gain3.py`) and both with fit chi2 <= 0.45. The chi2 test matters: on both backends a pair
  with one frame at ~1.6 d defocus can read the defocus and astigmatism far off (e.g. harness S1-a seed 3, defocus
  +0.58 d: raw 0.53 d instead of ~1 d, A (1.09, 0.61) um instead of (0.12, 0.42); twin S1-b seed 1: raw -0.69 instead
  of ~-2.3 um, which gave g = 0.39), and those pairs have chi2 0.77-1.6 against 0.12-0.37 for good pairs.
- Step |s| >= 0.2 d. While g is unknown the focus step is 0.6 x raw (loop gain 0.5-1.5 for g in 0.85-2.5: no
  divergence, no sign-flip cascade), but at least 0.3 d so that the next pair calibrates.
- g accepted only in 0.5-2.5 (else the previous value is kept), and a measured g below 0.8 is used as 0.8: an
  underestimated g over-corrects (the dangerous direction), an overestimated one only slows convergence.
- At most 3 extra calibration pairs; if g is still unknown the solver continues with damped steps (0.6 x raw) and
  half astigmatism corrections, and later same-stage repeats can still calibrate.
- Later repeats of a stage (the finest stage) re-measure g under the same guards; that tracks the stage dependence.
- Astigmatism: from a pair inside |raw| <= 0.9 d with chi2 <= 0.45, 0.5 x before calibration and 0.8 x after (a large
  astigmatism reads ~1.3 x high on the harness's probe); from a pair near focus with a poor fit (strong astigmatism
  does that on the twin) 0.3 x, so it cannot stall; from a pair outside the linear range 0 before calibration and
  0.3 x after.

Measured g in the final acceptance sweeps (raw logs `runs/accept_twin_clean.log`, `runs/accept_harness.log`; the
dirty sweep keeps only the final g in its JSON):

| backend | S1-a (15 kV) | S1-b (5 kV) | S1-c (15 kV) |
|---|---|---|---|
| twin, clean, first measured g (7 seeds) | 0.94-1.04, one 1.46 (seed 3) | 0.86-1.13 | 0.97-1.10 |
| twin, dirty, final g (7 seeds) | 0.80-1.04 | 0.89-1.03 | 0.86-0.98 |
| harness, first measured g (5 seeds) | 1.64, 1.80, 1.26, 1.05, 1.80 (seeds 3, 1, 2, 5, 7) | 1.48, 1.16, 1.42, 1.37, 1.49 | same as S1-a (same start) |

On the twin g is ~1 (alpha 6.36 / 9.08 mrad are right there); the slope at the 1 nm stage is ~0.65 (`diag_gain3.py`),
which the finest-stage re-measurement picks up (as 0.8, the floor). Cost on the twin: about one extra pair (~0.15 s)
per run. On the harness the expected g from the convergence angles alone is (7.79 / 6.36)^2 = 1.50 at 15 kV and
(9.73 / 9.08)^2 = 1.15 at 5 kV; the measured values include the probe-shape effect.

## Final scan rates

Safe rate per task (one slower than the twin-only solver): S1-a 3 (0.44 s), S1-b 2 (0.25 s), S1-c 2 (0.84 s). It gives
CNR 8.2-10 on the harness and 11-13.5 on the twin. The harness gives a lower CNR than the twin at the same rate
(34.7 nA at 15 kV and 20.4 nA at 5 kV read back, but fewer detected electrons per pixel; 9-14 % of the final-frame
pixels saturate at 255 because it has no contrast control). With the focus right, the earlier rates (2 / 1 / 1) gave
only 6.0-6.5 there.

One rate faster (S1-a 2, S1-b 1, S1-c 1) is used only if an image estimate of the CNR at that rate is >= 7
(`CNR_AIM`, `_final_rate`, `blurfit.contrast_to_noise`). The estimate uses only images already taken:
- **Input frames.** The two frames of the last good finest-stage focus pair, the same field.
- **Contrast.** Split the smoothed mean frame into bright and dark classes (Otsu). The contrast is the mean of the
  bright class minus the mean of the dark class.
- **Noise.** The shot noise of one frame, from the high-pass of the difference of the two frames over the dark class.
  The specimen cancels in the difference.
- **Scaling to the candidate rate.** CNR_fast = CNR_pair x sqrt(AP_PIXEL_DWELL(fast) / AP_PIXEL_DWELL(focus)). Shot
  noise goes as 1/sqrt(dwell), and both instruments normalise the grey scale to the dose. Without a dwell read-back
  the solver assumes 1.92 x per rate step.

Every bias in the estimate is on the low side:
- the pair frames are defocused by +-d;
- saturated gold reads low;
- amplifier noise adds to the measured noise.

Check against the truth CNR (`diag_cnr_est.py`, `diag_cnr_px.py`, and `cnr_pred_fast` against the final CNR in the
sweeps): predicted / true final CNR is 0.87-0.90 for S1-a on the twin, 0.78-0.84 on the harness, ~0.8 for S1-b and
~0.5 for S1-c (its last pair is at d = 1.5 um, so it never selects the fast rate). In focus, at the same rate and
pixel, the estimate is 0.8-0.98 of the truth on the twin.

Effect:
- The harness always gets the safe rate (S1-a cnr_pred_fast 5.1-6.1).
- Twin S1-a gets rate 2 (predicted 7.3-8.7, true 7.8-9.8), which saves 0.19 s.
- Twin S1-b gets rate 1 only when its predicted value reaches 7.
- Twin S1-c always gets rate 2.

A pass with margin comes before speed: the threshold 7 on a low-reading estimate means that a fast-rate frame has a
true CNR of about 7.8 or more.

Instrument time on the twin: S1-a 1.36-1.97 s, S1-b 1.17-1.50 s, S1-c 2.13-2.59 s (each pair ~0.15 s on the twin's
clock, plus the final frame and the client overhead); before these changes 1.03-1.10 / 0.95-1.19 / 1.69-1.89 s. The
difference is the slower final rate (+0.19 / +0.09 / +0.35 s) and about one calibration pair (~0.15 s). On the
harness (its own clock) 2.05-2.95 s, against ~4.7-5.1 s before: the setup no longer re-sets the aperture (1 s) and
the detector (0.5 s) when they are already right, and each pair sets AP_WD twice instead of three times.

## Calibration constants (fixed instrument responses, measured once from images)

| constant | value | meaning | measured by |
|---|---|---|---|
| `ALPHA` | 6.36e-3 rad | convergence semi-angle, 20 um aperture, 15 kV | taken in the draft from the twin's column read-out (`diag_pair.py`, TwinColumn: an instrument constant, not per seed). Cross-checked from images only by `diag_alpha_calib.py` (slope of the pair's blur difference vs known WD steps): 6.0e-3 rad (seeds 3, 7), i.e. within ~6 %. An ALPHA error only scales the focus step and the loop iterates, so it does not move the converged focus. |
| `J_STIG` | [[-0.257, -0.365], [0.375, -0.234]] um/% | astigmatism vector (image frame) per % stigmator X, Y | `diag_calib.py`: stigmators stepped +-1 % at exact focus, A from the focus-pair fit |
| `J_AP` | [[-0.473, 0.294], [-0.160, -0.284]] nm/um/% | image shift with focus per % aperture misalignment | `diag_calib.py`: aperture alignment stepped +-5 %, shift of focus pair / 2d |
| `G_SA` | [[1.500, 0], [0, -1.496]] nm/%/% | stigmator-wobble shift / (2 delta) per % centring error | `diag_stigalign_calib.py` (below) |
| `FIELD_REF_M` | 1003.4e-3 m | field width = FIELD_REF_M / AP_MAG | read-back AP_PIXEL_SIZE |

### 5 kV (S1-b)

| constant | 5 kV value | how measured |
|---|---|---|
| alpha | 9.08e-3 rad | `diag_alpha_calib.py SEED PX D S1-b truth`: image-only slope of the pair's blur difference against known WD steps of -3 ... +3 um. 8.82 mrad (seed 3, 3 nm, d 1.5 um), 8.77 (seed 7, same), 8.67 (seed 1, 2 nm, d 1 um). The twin's model value is 9.08 mrad. The same method at 15 kV gives 5.98 mrad (seed 7) against the 6.36 used, i.e. the image-only slope reads 3-6 % low at both EHTs. 9.08 mrad was chosen, for the same reason as 6.36 at 15 kV: an alpha slightly larger than the true value under-corrects (each step removes ~90-95 % of the error), so the WD and stigmator corrections converge monotonically. With the 15 kV value 6.36 every estimate was ~2x too large and flipped sign each round. |
| J_STIG | unchanged | `diag_calib.py 3 S1-b 9.08 2 0.7`: columns X (-0.2575, +0.378), Y (-0.3625, -0.231) um/% against (-0.257, +0.375), (-0.365, -0.234) at 15 kV |
| J_AP | unchanged | same run: [[-0.472, 0.294], [-0.161, -0.285]] nm/um/% against [[-0.473, 0.294], [-0.160, -0.284]] |
| G_SA | unchanged | `diag_stigalign_calib.py 3 3 4 S1-b`: [[1.494, 0.004], [-0.001, -1.496]], fit rms 0.038 nm/% |

The truth in the `truth` / calib runs is used only to put the column at focus before the steps; the slopes use only
the control steps. Because the blur per um of defocus is 1.43x larger at 5 kV, the S1-b stages use 1.5x coarser
pixels at the same d (first stage 15 nm, d = 5 um: 120-300 usable frequencies with start defocus up to 7 um), and
the stigmator step per stage is clipped at 12 % instead of 8 % (seed 2 starts with ~12 % residual stigmator; with
8 % the leftover astigmatism biased the second stage and the WD overshot once).

`G_SA`: `diag_stigalign_calib.py 3 3 4` (seed 3, 3 nm pixels, delta 4 %) uses hidden state only to put the column at
exact focus, stigmation and aperture alignment. It then steps AP_STIG_ALIGN_X/Y by 0, +-2, +-6 and (+-4, 4) % around
an arbitrary base. For each step it measures the stigmator-wobble shift from the images and fits
shift / (2 delta) = G_SA @ step + offset by least squares. The fit uses only the control steps, not the hidden
residual. Result: G = [[1.4998, 0.0009], [0.0008, -1.4957]], fit rms 0.018 nm/%. The y sign is negative because
image y runs down. The off-diagonal terms are below the noise and are set to 0.

## diag_*.py (development only; most of them use hidden twin state and are NOT part of the solve path)

- `diag_run.py SEEDS [zero|rand|dirty|keep] [TASK]`: runs `solve()` and compares with the truth (defocus, residual stigmation,
  aperture, centring).
- `diag_dirty.py [--task S1-b] SEED ...`: acceptance from a dirty start. Before `solve()` it sets random stigmators (+-5 %),
  AP_STIG_ALIGN (+-10 %), AP_APERTURE_ALIGN (+-10 %), SE2, store 2048 * 1536, another magnification and scan rate.
  It then prints the same JSON line as the CLI. The session clock restarts after the dirtying.
- `diag_stigalign_calib.py`: measures `G_SA` (see above).
- `diag_alpha_calib.py SEED [px] [d] [TASK] [truth]`: image-only measurement of the convergence angle (with `truth`,
  hidden state only to start at focus).
- `diag_calib.py SEED [TASK] [alpha_mrad] [px] [d]`: measures `J_AP` and `J_STIG` (truth only for exact focus).
- `diag_tasks.py TASK SEEDS PX STORE RATES`: runs solve() and then tries final-frame scan rates (hidden residuals).
- `diag_centring.py`: CNR at truth focus/stigmation with the centring error left vs nulled (shows the cause of the
  dose failures).
- `diag_field.py`: field contents (material fractions, signal) per seed and pixel size.
- `diag_cnr.py`, `diag_current.py`, `diag_det.py`, `diag_mat.py`: CNR versus detector / current / material checks.
- `diag_pair.py`, `diag_dbg.py`, `diag_explore.py`, `diag_state.py`: early exploration of focus pairs and twin state.
- `diag_gain3.py BACKEND TASK SEED`: the pair estimate, its fit chi2 and the 3-frame curvature against a known true
  defocus (hidden state to put the column at focus), per stage; shows the response slope (gain), the saturation and
  the bad (high-chi2) pairs on both backends.
- `diag_solve_truth.py BACKEND TASK SEED [dirty]`: `solve()` verbose with the true defocus and astigmatism of every frame.
- `diag_bigastig.py BACKEND TASK SEED DX DY`: `solve()` from a large stigmator error (e.g. +7, +7 %).
- `diag_cnr_est.py BACKEND TASK SEEDS`: image CNR estimate of every focus pair compared with the truth CNR of the same
  frames and of the final frame.
- `diag_cnr_px.py BACKEND TASK SEED`: after solve(), truth CNR and the estimate against pixel size, store and rate.
- `diag_gain_astig.py TASK SEED AX AY`: harness stage-0 reading against the true defocus, with the astigmatism nulled
  and with a fixed astigmatism.
- `diag_vrun.py BACKEND TASK SEED [dirty]`: solve() verbose from a clean start or the verifier's dirty start, with
  the result and the dose estimate.
- `diag_ap_focus.py SEED`: checks that an aperture-alignment change does not move the twin's focus-pair estimate.
- `diag_harness_pair.py`, `run_harness.py`: the earlier harness checks (the estimator against the harness truth; the
  unmodified solver through a shim that answered 0 for the missing controls, log in `runs/harness_sweep.txt`).

## Results

Fix round 1 (the verifier's set, `runs/fix1_verify_batch.sh`): one run at a time, a fresh CLI process per run (dirty
start: `runs/verify_dirty.py`). Raw JSON: `runs/fix1_verify_results.jsonl`. Verbose logs: `runs/fix1_twin_b.log` and
`runs/fix1_harness_b.log`. 51 of 51 runs passed, with no traceback.

Twin (option A), 21 runs: clean seeds 3, 2, 13, 99, 500; dirty seeds 5, 21.

| task | resolution (nm) | CNR | final rate | time (s) | score |
|---|---|---|---|---|---|
| S1-a | 0.80-0.89 | 7.8-9.7 | 2 | 1.12-1.39 | 0.977-0.982 |
| S1-b | 0.99-1.18 | 8.6-11.9 | 2 (dirty seed 5: 1) | 1.13-1.54 | 0.975-0.982 |
| S1-c | 0.80-1.28 | 11.0-11.1 | 2 | 2.10-2.53 | 0.960-0.966 |

Harness (option B), clean seeds 3, 1, 2, 5, 7, 0, 4, 8, 13, 21: 30 runs, no shim, always the safe rate. Identical to the
previous round, because the harness is deterministic and its estimate never selects the fast rate.

| task | resolution (nm) | CNR | time (s) | score |
|---|---|---|---|---|
| S1-a | 0.63-0.64 | 8.5-10.0 | 2.24-2.76 | 0.956-0.964 |
| S1-b | 0.88-1.25 | 8.2-8.6 | 2.05-2.57 | 0.959-0.967 |
| S1-c | 0.63-0.91 | 9.0-9.1 | 2.33-2.85 | 0.955-0.963 |

Previous round on the twin: S1-a 1.38-1.88 s, S1-b 1.20-1.50 s, S1-c 2.17-2.91 s.

Before (unmodified solver through the shim, `runs/harness_sweep.txt`): S1-a seed 1 failed (8.30 nm, CNR 4.57),
S1-c seeds 1 / 5 reached only 5.89 / 4.44 nm, all CNR 4.6-6.6, ~5 s each.

The twin-verified solver before these changes is kept as `runs/s1_solver_twin_backup.py` (and `blurfit.py` as
`runs/blurfit_twin_backup.py`; the only change there is the extra `chi2` output).

### Why the harness's measured g at 15 kV scatters (1.05-1.80)

The verification round found g = 1.05 (seed 5) and 1.08 (seed 21) against 1.26-1.80 on the other seeds. With the
truth (`diag_gain3.py`, `diag_gain_astig.py`; `runs/fix1_gain3_harness.txt`, `runs/fix1_gain_astig5*.txt`), the
harness's stage-0 response (10 nm pixels, d = 5 um) is not linear in the defocus, and the solver measures g correctly
for the part of the curve it uses.

Seed 5, astigmatism nulled: the readings for true defocus -2.0 / -1.25 / -0.5 / 0 / +0.25 / +1.0 um are
-3.42 / -2.08 / -0.04 / +0.02 / +0.24 / +1.84 um. The slope is ~1.7 beyond ~1 um and ~1 (with a dead zone) within
0.5 um of focus. The fit's own standard error is 0.04-0.1 um, so the shape is systematic, not noise.

The fitted slopes over +-0.8 d differ by stage and seed:

| harness seed | stage 0 (10 nm, d 5 um) | stage 1 (3 nm, d 1.5 um) | stage 2 (1 nm, d 0.3 um, offset ~+0.09 um) |
|---|---|---|---|
| 5 | 1.39 | 1.51 | 0.96 |
| 21 | 1.22 | 1.66 | 1.05 |
| 1 | 1.59 | 1.78 | 1.12 |

On seeds 5 and 21 the second calibration pair fell within 0.25 um of focus, so the chord slope is ~1.05. On seeds
1, 3 and 7 both pairs were 1-2 um out, so it is ~1.7. Neither value is "the" gain: no single gain describes this
column. A per-stage recalibration would cost a second pair at stage 1 on every run, including the twin, so it is not
done.

Effect: with g = 1.05 the stage-1 loop gain is 0.85 x 1.5 / 1.05 = 1.2, so a 0.1 um residual changes sign once at the
transition to the 1 nm stage. The 1 nm stage then converges (slope ~1). All 30 harness runs end at 0.63-0.64 nm (one at
0.91 nm) with |A| < 0.02 um.

## Known limits / fragility

- Calibration accuracy on the harness: its response is field- and defocus-dependent (wave-optical probe), so the
  measured g scatters (15 kV: 1.05-1.80 against ~1.6-1.8 near focus). A low value (seeds 2 and 5: 1.26 and 1.05)
  over-corrects once: defocus -1.33 -> +0.20 -> -0.03 um (seed 2) and +0.15 -> +0.25 -> -0.03 um (seed 5), i.e. one
  or two small sign flips at the 0.03-0.2 um level before convergence; both still end at 0.63-0.64 nm. On the twin
  the defocus residual after calibration shrinks without sign flips except at the noise floor (|df| <= 0.03 um,
  seeds S1-a 42 and S1-b 42); |A| shrinks monotonically in every run on both backends.
- Very large astigmatism (several um) biases the calibration pair: twin S1-a seed 3 measured g = 1.46 (safe: slower,
  4 fine pairs) and a +7 / +7 % stigmator error on S1-b gave 0.68 (used as 0.8, one sign flip at stage 1; passed,
  `diag_bigastig.py`).
- The chi2 limit (0.45) and the calibration range (0.6 d) were set from `diag_gain3.py` on both backends (good pairs
  0.12-0.37, bad 0.75-1.6); a pair at 0.42 still passed the test once (twin S1-a seed 3, strong astigmatism).
- Final scan rate: the fast rate is chosen only from a conservative image estimate. The safe rate is never made slower,
  so on a much dimmer field or a noisier detector the CNR could be lower than seen here. Minimum CNR seen: 8.2 on the
  harness (S1-b) and 7.8 on the twin (S1-a at rate 2).
- Twin time includes the client's computing time (wall clock). The FFTs use `scipy.fft` with threads (numpy fallback),
  but times vary by ~0.1 s with machine load.
- S1-c time on the twin: ~0.7 s is counted after the grab, mostly `score_s1` fetching the 2048 * 1536 truth maps
  before it reads the clock (not in the solver's hands).
- The final defocus has a small systematic bias of about -0.01 to -0.05 um on the twin; on the harness the 1 nm stage
  reads ~+0.06 um at true focus. Resolution stays well inside the limit.
- The calibrations are for 15 kV and 5 kV, the 20 um aperture and WD ~5.8 mm; other EHTs need an `EHT_CAL` entry (at
  least a starting convergence angle; the gain is then measured in the run). A different column needs
  `diag_calib.py` / `diag_stigalign_calib.py` run again for J_STIG, J_AP, G_SA.
- The focus wobbler (DP_WOBBLE) cannot be set through Set on the twin, so the solver assumes it is off.
- On the harness 9-14 % of the final-frame pixels saturate (no contrast control); the CNR above already includes that.
