# Task 3.6 · Autonomous CNT characterization (solution)

The agent drives the organizer’s `temtwin` simulator and produces diameter distributions in the organizer’s NPZ format. It conducts a wide survey, nominates elongated features from camera pixels, centers promising locations using image shift, and selects magnification, defocus and exposure for the next measurement. It blanks the beam during stage motion and uses 80 kV in the simulator.

**Read first:** [Judge guide / root README](../README.md) · [2-page summary](../output/HACKATHON_2Page_Summary.pdf) · [40-page full report](../output/CNT_3_6_Full_Report.pdf) · [Protocol report](../output/TEM_Diameter_Protocol_Report.pdf) · [Artifact study](../output/TEM_Twin_Artifacts_Report.pdf) · [Hackathon summary](../HACKATHON_SUMMARY.md) · [Setup and reproduction](../SETUP.md) · [Physics notes](../docs/PHYSICS.md) · [Fringe and weighting maths](../docs/FRINGE_AND_WEIGHTING.md)

## Headline result (protocol detector, default)

The current default is the literature diameter protocol (`--detector protocol`, implemented in `solution/measure.py: measure_protocol`) with extended Scherzer defocus (−77.5 nm at 80 kV, Cs = 1 mm). See [Protocol report](../output/TEM_Diameter_Protocol_Report.pdf) and full report Section 16 for the two-approach rationale.

**3 seeds (11, 19, 23) × 25 held-out specimens, 12 frames, 384 px, 80 kV:**

| Strategy (protocol detector) | Mean W1 (nm) | 95% CI | Mean instrument time (s) |
| --- | ---: | ---: | ---: |
| Reactor-log prior | 0.437 | 0.284–0.600 | 0.0 |
| Active, CDF blend update | 0.527 | 0.388–0.673 | 21.2 |
| Active, Bayesian posterior update | **0.383** | 0.250–0.525 | 21.2 |
| Fixed high-magnification fields | 0.748 | 0.639–0.879 | 36.8 |

Paired comparisons on the same specimens and seeds (protocol run):

- **Posterior update minus prior:** −0.054 nm, 95% CI −0.111 to −0.012 nm;
  better on 15 of 25 specimens, worse on 8, tied on 2. Under the legacy detector
  this difference was −0.019 nm (CI −0.074 to +0.025) and not distinguishable
  from zero. With the protocol detector the improvement over the prior alone is
  now small but statistically significant, and it holds on all three seeds
  individually (mean W1 0.370, 0.420, 0.359 versus 0.437).
- **Posterior minus CDF blend:** −0.144 nm, CI −0.218 to −0.077 nm.
- **CDF blend minus prior:** +0.090 nm, CI +0.035 to +0.151 nm (significantly
  worse).
- **Fixed fields minus prior:** +0.312 nm, CI +0.219 to +0.405 nm.
- Paired intervals resample the 25 specimen-level (seed-averaged) differences;
  see [`multiseed_paired_analysis.json`](../output/results_data/multiseed_paired_analysis.json).
- The headline Bayesian policy is selected with `--update posterior`; the CLI default is `--update cdf`.

The full evaluation details and caveats are in [Step 4](#step-4-3-seed-25-specimen-evaluation-with-the-protocol) below. Results: [`multiseed_eval.json`](../output/results_data/multiseed_eval.json), [`multiseed_per_specimen.csv`](../output/results_data/multiseed_per_specimen.csv).

## Archived organizer benchmark (legacy detector)

The [organizer’s scorer](results/benchmark/organizer_scores.txt) evaluated all 25 public specimens with the original **legacy detector and legacy defocus recipes**; each imaging policy had a 12-frame budget. These files are kept for audit and are the benchmark context used in the artifact study. They **predate the protocol update** and are not the protocol headline above.

| Policy | Mean final Wasserstein-1 (nm) | Mean instrument time (s) |
| --- | ---: | ---: |
| Active survey and targeted imaging | **1.499** | **20.86** |
| Fixed high-magnification fields | 1.697 | 36.80 |
| Reactor log only | 1.701 | 0.00 |

Active imaging reduced mean error by 12% and instrument time by 43% relative to fixed imaging. It contributed 37 confidence-filtered measurements across 12 specimens. The median visible segment length among those measurements was 18 nm. The remaining specimens retained their reactor-log distributions.

[Wasserstein distance over instrument time](results/benchmark/wasserstein_vs_time.png) carries the last available estimate forward after a run ends.

## Run locally

From the repository root, with `temtwin` built as described in [`SETUP.md`](../SETUP.md), the current protocol + Bayesian run is:

```sh
~/temenv/bin/python solution/agent.py \
  --data ~/repositories/cab-ucf/tem_cnt_data \
  --split eval --samples S4 S8 S15 --policies active prior \
  --prior mixture --update posterior \
  --detector protocol --voltage-kv 80 \
  --frames 12 --pixels 384 --seed 19 \
  --out results/check
```

Do not pass `--calibration results/calibration.json` for the headline protocol run: that file is the legacy training-fitted width ramp used by the original archived organizer benchmark. To reproduce that archived legacy behaviour from this directory:

```sh
./run.sh --samples S4 S8 S15 --frames 12 --pixels 384 \
  --policies active fixed prior --detector legacy \
  --calibration results/calibration.json --out results/legacy-check
```

`./run.sh` prepends `solution/.runtime` to `PYTHONPATH` if present and uses `TEM_PYTHON` if set; otherwise it uses the Python interpreter with `temtwin` installed. For a fresh install, create a Python environment, install `numpy scipy matplotlib` and `tomli` for Python before 3.11, then use `~/temenv/bin/pip install ~/repositories/cab-ucf/tem_sim/py`. The TEM extension requires Rust. Use `--no-score` for blind prediction and `--save-frames` to retain the camera inputs.

### Prior and stopping options

- `--prior {mixture,rbf}` — prior model. **`mixture` (default)** is a
  parametric-mixture prior: it places the main CNT population at
  `0.85 × catalyst_nm` (fitted log-width σ ≈ 0.22; starting value 0.24) and,
  when that median is below ~2.5 nm, adds a double-wall peak at the fitted
  multiplier 1.525× (literature starting value 1.35×) with weight `0.6 × feed`.
  Its five constants are fitted on the training distributions only (training
  W1 0.519 nm). `rbf` keeps the legacy kernel-ridge prior.
- `--update {posterior,cdf}` — imaging update: Bayesian posterior update
  (`posterior`; used for the headline protocol result, requires
  `--prior mixture`) or CDF blend (`cdf`; default).
- `--detector {protocol,legacy}` — literature protocol (default) or legacy
  paired-fringe detector.
- `--max-empty-surveys N` — return the prior after `N` consecutive surveys
  that nominate no target, so budget is not wasted on specimens where
  imaging is unlikely to help. Off by default.
- `--min-expected-gain NM` — raise the early-stop threshold so the run ends
  once two successive successful fields change the CDF by less than `NM`.

## Measurement and validation

- At zero instrument seconds, the agent predicts diameter quantiles from the reactor log using the 33 organizer training specimens. Target geometry is used only by the simulator and the separate scoring code.
- The legacy detector looks for persistent parallel wall fringes and converts their spacing using the frame’s pixel-size readout. It estimates projected length from the contiguous visible wall segment and flags clipping at the detector boundary. The archived training audit matched image detections to simulator tubes and fitted a wide-tube outer-diameter correction, confidence threshold and image weight by leave-one-specimen-out evaluation; this is the legacy calibration path used for the archived benchmark. The protocol detector below replaces it as the default.
- The fixed control samples predetermined fields with the same high-resolution detector and calibration. The reactor-log control acquires no frames. Comparisons use the same specimens and a maximum of 12 camera frames per imaging policy. Acquisition time includes stage motion and camera exposure from an already loaded specimen.

## Literature measurement protocol (`--detector protocol`)

The default detector follows the published TEM practice for measuring nanotube
diameters, instead of the legacy "strongest paired fringes" rule. See the
standalone [protocol report](../output/TEM_Diameter_Protocol_Report.pdf).

- **Two diameters per tube.** The two strongest dark minima across the tube are
  the wall bands; their centre-to-centre spacing is the **inner** diameter.
  The **outer** diameter is read at the outer edge of each wall band, where the
  contrast rises steepest into the bright Fresnel fringe outside the wall. The
  next dark minima further out ("outermost minima") are recorded separately as
  `outer_minima_diameter_nm`. `Tube.diameter_nm` reports the outer diameter.
- **Scherzer setting.** Measurement optics use the extended Scherzer defocus
  `-1.2 sqrt(Cs lambda)`: −77.5 nm at 80 kV and −83.7 nm at 60 kV with Cs = 1 mm.
  `--voltage-kv 60` switches the whole run (including `ht` in `acquire`) to 60 kV
  and recomputes the defocus; `--detector legacy` restores the old fixed
  −28/−42/−65 nm recipes for comparison.
- **Straight-segment check.** The matched segment is split into three
  longitudinal blocks and re-measured with the full-segment wall positions as
  hints. A tube is accepted only if both diameters and the wall centre repeat
  in all three blocks, so bent, broken or overlapping tubes are rejected.
- **Suspended check.** Detected tube strips are geometrically masked out and the
  remaining background is scored for amorphous-film speckle in the 0.5–1.4 /nm
  band, normalised against clean vacuum frames. Tubes over a hole score near
  zero; tubes lying on support film score higher and are flagged
  `suspended=False`.
- **FFT cross-check.** The wall-to-wall repeat distance is re-derived from the
  autocorrelation of the transverse profile and compared with the direct
  reading; a mismatch sets `fft_ok=False`.

`require_straight`, `require_fft` and `require_suspended` control which checks
reject a detection rather than only flagging it (straightness is required by
default).

## Validation: old detector vs protocol

From the repository root:

```sh
~/temenv/bin/python solution/validate_protocol.py \
  --data ~/repositories/cab-ucf/tem_cnt_data --frames 3
```

This runs both detectors on the **same** camera frames: all 33 training specimens, 3 target fields each (99 frames) at Scherzer defocus, 80 kV. Every detection is matched geometrically to a simulator `truth.tubes` segment and compared with the true outer *and* inner diameters. Results in [`protocol_validation.json`](../output/results_data/protocol_validation.json) and [`protocol_validation.csv`](../output/results_data/protocol_validation.csv).

| | Legacy detector | Protocol detector |
| --- | ---: | ---: |
| Detections / matched | 168 / 158 (94%) | 158 / 144 (91%) |
| vs true **outer** — bias | **−1.44 nm** | **+0.13 nm** |
| vs true **outer** — MAE | 1.47 nm | 0.19 nm |
| vs true **inner** — bias | +0.50 nm | +0.15 nm |
| vs true **inner** — MAE | 0.59 nm | 0.22 nm |

By true outer diameter (MAE against the outer diameter):

| True outer | n (legacy / protocol) | Legacy | Protocol |
| --- | ---: | ---: | ---: |
| 0–2 nm | 18 / 13 | 0.27 nm | 0.43 nm |
| 2–4 nm | 28 / 22 | 0.83 nm | 0.24 nm |
| 4–6 nm | 4 / 7 | 0.90 nm | 0.13 nm |
| ≥6 nm | 108 / 102 | 1.86 nm | 0.15 nm |

The legacy detector locks onto the two strongest fringes, which on multi-wall
tubes are the *innermost* walls, so it effectively reports the inner diameter
and under-reads the outer diameter by more the thicker the tube. On single-wall
tubes (outer = inner) the two detectors agree, and below 2 nm the legacy reading
is slightly closer because the protocol's outer-edge search adds about +0.4 nm
on walls separated by only a pixel or two.

Check pass rates on matched protocol detections: straight 100%, FFT 90.3%,
suspended 70.8%, all three 64.6%, mean confidence 0.94.

Segment-level recall (0.241 legacy, 0.219 protocol over 644 truth segments in frame) counts every truth segment in the field, including ones too faint, too short or too overlapped to be measurable.

Limitations of this validation: it is an offline detector-accuracy test, not an
end-to-end scoring run — ground truth is used to pick targets and to match
detections. The suspended-check reference table is calibrated on simulator
vacuum frames at 80 kV and would need re-measuring on a real microscope or at
60 kV.

## Step 4: 3-seed, 25-specimen evaluation with the protocol

Because step 3 was positive overall (width error much lower; slightly fewer
matches), the full held-out evaluation was rerun with the new detector. Same
seeds (11, 19, 23), 25 evaluation specimens, 12-frame budget, 384 px frames,
80 kV, and the same prior/update/policy code as the legacy baseline. The legacy
detector used its original −28/−42/−65 nm defocus recipes; the protocol run uses
the new detector at Scherzer defocus (−77.5 nm). Neither run uses the legacy
empirical calibration file. Legacy results are preserved in
[`multiseed_eval_legacy.json`](../output/results_data/multiseed_eval_legacy.json)
and [`multiseed_per_specimen_legacy.csv`](../output/results_data/multiseed_per_specimen_legacy.csv).

| Strategy (25 specs × 3 seeds) | Protocol W1 (nm) | 95% CI | Legacy W1 (nm) | Mean time (s) |
| --- | ---: | ---: | ---: | ---: |
| Reactor-log prior | 0.437 | 0.284–0.600 | 0.437 | 0.0 |
| Active, CDF blend update | 0.527 | 0.388–0.673 | 0.470 | 21.2 |
| Active, Bayesian posterior update | **0.383** | 0.250–0.525 | 0.417 | 21.2 |
| Fixed high-magnification fields | 0.748 | 0.639–0.879 | 0.437 | 36.8 |

- **Fixed fields** are much worse than the prior (0.748 nm). The fixed policy
  measures a mean of 2.51 tubes per run; active imaging measures 3.73, with
  18 of 75 active runs (24%) finding no tube at all.

How to read this: the protocol + Scherzer changes the end-to-end conclusion for
the Bayesian update only. The outer/inner diameter accuracy gains measured in
step 3 (0.19/0.22 nm MAE) are large; the end-to-end W1 gain over the prior is
much smaller (about 12% lower mean W1) and still leaves most of the error to the
few specimens where the prior is wrong. The CDF blend and fixed baseline get
worse, not better. This is a bundled comparison — detector plus measurement
defocus — against the stored legacy baseline; step 3 is the detector-only
comparison on identical frames. It is an internal held-out W1 against simulator
reference quantiles, not a new organiser encrypted-set score. These internal
numbers use the mixture prior and are not directly comparable to the archived
25-specimen organiser benchmark above, which used the legacy detector and RBF
prior.

Reproduce from the repository root with:

```sh
~/temenv/bin/python archive_code/multiseed_eval.py \
  --cnt-data ~/repositories/cab-ucf/tem_cnt_data \
  --seeds 11 19 23 --frames 12 --pixels 384 \
  --detector protocol --voltage-kv 80
```

Results: [`multiseed_eval.json`](../output/results_data/multiseed_eval.json) and
[`multiseed_per_specimen.csv`](../output/results_data/multiseed_per_specimen.csv).

## Outputs

- [Benchmark](results/benchmark/) contains the archived legacy-detector distributions, instrument-time traces, detection metadata, plot, and organizer scores.
- [Training calibration](results/calibration.json) records the legacy fitted width correction and weighting. [Training audit](results/training_audit.csv) lists the paired-wall detections and accessible simulator matches. To reproduce it, run `python3 calibrate.py --frames 12 --survey-c2 20.0 --out audit.csv` with `temtwin` importable, then `python3 fit_calibration.py audit.csv calibration.json`. The archived audit uses the original survey intensity setting of 20.0. The final agent uses 20.8 after a training-only comparison of target yield.
- [`results/digital_twin_mixture/`](results/digital_twin_mixture/) holds the live digital-twin mixture-prior run outputs.
- `trace.csv` records Wasserstein-1 distance, instrument seconds, settings and detections after each frame. `tubes.csv` records apparent and calibrated diameters, visible lengths, confidence and coordinates.

On crowded or faint fields, fringes can merge, disappear, or be confused with the support. No image update is made when the detector yields no acceptable pair. Length values describe the visible projected segment. Full contour lengths, live microscope behavior, and the encrypted final set have yet to be verified.
